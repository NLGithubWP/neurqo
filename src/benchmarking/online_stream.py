"""Prequential online training over a query stream (TKDE buffer-management study).

Runs inside the release/development container like ``dataset_training``
(``NEURQO_LOCAL_RUNTIME=1``).  The request JSON arrives on stdin; its
``operation`` is one of

* ``prepare``   compatibility analysis, Action config and catalog snapshot;
* ``explain``   PostgreSQL estimated cost and rows for a query list;
* ``screen``    one plain PostgreSQL run per query under the timeout cap;
* ``collect``   fixed profiles (``pg``, ``neurqo_none``, ``query_split`` ...);
* ``bootstrap`` replay-only pretraining on the warm-start queries;
* ``stream``    test-then-train over the stream windows with one buffer strategy.

``stream`` executes each window's queries once with the current model (these
runtimes are the reported online latency), records the window in the buffer,
and retrains from the current checkpoint on the current batch plus the queries
the buffer keeps (ShiftHandler's retraining set).  Buffer strategies:

* stateless (``experience.online_buffer``): keep_all, fifo, reservoir, frozen, ...
* clustered (``experience.online_medoids``): ``cbp`` and ``lwp`` (ShiftHandler),
  ``w_cbp`` (stake-weighted clustering), ``s_cbp`` (savings-weighted clustering:
  weight = cost(neurqo_none) - best fixed cost, i.e. the time a good choice saves
  over the default, not how badly the worst action fails), ``w_regret``
  (+ residual-regret capacity); ``trigger: true`` adds shift/regret-triggered
  retraining.
* history (unlimited buffer): ``risk`` diagnoses every past query with the current
  model (runtime at risk, no update) and retrains on one representative per
  stake-weighted cluster plus the riskiest queries; ``risk_uw`` (unweighted
  clustering) and ``risk_nocov`` (no cluster representatives) are its ablations.

The request may name the ``workload`` (default ``STATS_ONLINE``) and its
``fixed_labels`` (fixed profiles whose costs define the runtime at stake).

``diagnose_bound: true`` diagnoses the history in decreasing runtime at stake and
stops once no remaining query can enter the m riskiest (risk <= stake).
``diagnose_cache: true`` reuses the replay targets of past queries across diagnoses
(their experience is final once they are history), so each diagnosis builds only
the newly arrived queries' targets.
``prune_checkpoints: true`` keeps only the newest retrained checkpoint (disk).
``simulate: true`` replaces execution with the model's greedy root decision
(``--diagnose-output`` on the window) priced by the measured fixed profiles
(decision 1 = ``query_split``, else ``neurqo_none``), and trains on the fixed
experience only.  It needs no database and is for screening designs; reported
results come from executed runs.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import psycopg2
import psycopg2.errors

from benchmarking.database_runner import create_catalog_snapshot
from benchmarking.dataset_training import compatibility_manifest
from benchmarking.orchestration import run_command
from benchmarking.utils import write_json_atomic
from benchmarking.workloads import ROOT, connect, query_sql
from experience.online_buffer import STRATEGIES as STATELESS, QueryRecord, select_queries
from experience.online_medoids import (
    Arrival, ClusterBuffer, FeatureSpace, HistoryClusters, ODMedoids, RetrainTrigger,
    calibrate_lambda, plan_relations, select_replay,
)
from optimization.actions import workload_metrics

WORKLOAD = "STATS_ONLINE"
FIXED_LABELS = ("neurqo_none", "query_split")
CLUSTERED = {
    "cbp": {"weighted": False, "population": "cbp"},
    "lwp": {"weighted": False, "population": "lwp"},
    "w_cbp": {"weighted": True, "population": "cbp"},
    "s_cbp": {"weighted": True, "population": "cbp", "weight": "savings"},
    "w_regret": {"weighted": True, "population": "regret"},
}
HISTORY = {
    "risk": {"weighted": True, "coverage": True},
    "risk_uw": {"weighted": False, "coverage": True},
    "risk_nocov": {"weighted": True, "coverage": False},
}


def report_root(workspace: Path) -> Path:
    return workspace / "reports" / WORKLOAD.lower()


def runner_command(request: dict, *, experiment: str, profiles: str, query_ids,
                   experience_db: str, action_config: Path | None = None,
                   baseline: Path | None = None, execution_cache: str = "read-write",
                   **options) -> list[str]:
    workspace = Path(request["workspace"])
    command = [
        sys.executable, "-m", "benchmarking.action_runner",
        "--workload", WORKLOAD, "--host", "127.0.0.1", "--port", "5432",
        "--user", "neurdb", "--container", "local", "--pgdb-root", str(workspace),
        "--experience-db", experience_db, "--output-root", str(workspace / "reports"),
        "--ai-port", str(request["ai_port"]),
        "--action-config", str(action_config or workspace / "action-config.json"),
        "--catalog-path", str(workspace / "catalog.json"),
        "--experiment-id", experiment, "--profiles", profiles,
        "--warmups", "0", "--measurements", "1", "--correctness", "strict",
        "--execution-cache", execution_cache, "--cache-match-mode", "statewise",
    ]
    if baseline is not None:
        command += ["--baseline-json", str(baseline)]
    for query_id in query_ids:
        command += ["--query-id", query_id]
    for key, value in options.items():
        command += ["--" + key.replace("_", "-"), str(value)]
    return command


def trainer_command(request: dict, *, experience_db: str, output: Path, policy_version: str,
                    base_checkpoint: Path, replay_ids, replay_groups, epochs: int,
                    reward_scale_ms: float, query_loss_output: Path | None = None,
                    diagnose_output: Path | None = None, diagnose_stakes: Path | None = None,
                    diagnose_top: int | None = None, diagnose_cache: Path | None = None) -> list[str]:
    workspace = Path(request["workspace"])
    command = [
        sys.executable, "-m", "training.experience_trainer",
        "--experience-db", experience_db, "--catalog-path", str(workspace / "catalog.json"),
        "--workload", WORKLOAD.lower(), "--output", str(output),
        "--policy-version", policy_version, "--hidden", "128", "--device", "cpu",
        "--torch-threads", "1", "--lr", "0.0003", "--epochs", "4", "--batch-size", "64",
        "--entropy", "0.02", "--gamma", "0.99", "--lambda-gae", "0.95",
        "--initial-sched-alpha", "0.5", "--initial-action-bias", "0.5",
        "--initial-policy-profile", "postgres", "--reward-scale-ms", str(reward_scale_ms),
        "--reward-clip", "30.0", "--action-ablation", "none", "--state-ablation", "none",
        "--split-protocol", "random", "--fold", "a",
        "--replay-epochs", str(epochs), "--replay-batch-size", "64",
        "--replay-minimum-samples", "1", "--replay-importance-power", "0.5",
        "--sched-replay-temperature", "0.1", "--replay-action-cost-temperature", "0.0",
        "--seed", str(request.get("seed", 42)), "--base-checkpoint", str(base_checkpoint),
        "--replay-only",
    ]
    if request.get("replay_cost_sensitive", True):
        command.append("--replay-cost-sensitive")
    if query_loss_output is not None:
        command += ["--query-loss-output", str(query_loss_output)]
    if diagnose_output is not None:
        command += ["--diagnose-output", str(diagnose_output)]
    if diagnose_cache is not None:
        command += ["--diagnose-cache", str(diagnose_cache)]
    if diagnose_stakes is not None and diagnose_top:
        command += ["--diagnose-stakes", str(diagnose_stakes), "--diagnose-top", str(diagnose_top)]
    for query_id in replay_ids:
        command += ["--replay-query-id", query_id]
    for group in replay_groups:
        command += ["--replay-group", group]
    return command


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text())


def charged(entry: dict) -> float:
    return float(entry["median_charged_ms"])


# ---------------------------------------------------------------- operations
def prepare(request: dict) -> None:
    workspace = Path(request["workspace"])
    ids = request["query_ids"]
    queries = {qid: query_sql(WORKLOAD, qid) for qid in ids}
    write_json_atomic(workspace / "compatibility.json", compatibility_manifest(WORKLOAD, queries))
    write_json_atomic(workspace / "action-config.json", request["action_config"])
    for name, config in (request.get("extra_action_configs") or {}).items():
        write_json_atomic(workspace / f"action-config-{name}.json", config)
    connection = connect(WORKLOAD, host="127.0.0.1", port=5432, user="neurdb")
    try:
        with connection.cursor() as cursor:
            cursor.execute((ROOT / "config/setup_database.sql").read_text())
    finally:
        connection.close()
    create_catalog_snapshot(
        SimpleNamespace(workload=WORKLOAD, host="127.0.0.1", port=5432, user="neurdb"),
        workspace / "catalog.json",
    )


def explain(request: dict) -> None:
    workspace = Path(request["workspace"])
    result = {}
    connection = connect(WORKLOAD, host="127.0.0.1", port=5432, user="neurdb")
    try:
        with connection.cursor() as cursor:
            cursor.execute("SET statement_timeout = 10000")
            for qid in request["query_ids"]:
                cursor.execute("EXPLAIN (FORMAT JSON) " + query_sql(WORKLOAD, qid).strip().rstrip(";"))
                plan = cursor.fetchone()[0][0]["Plan"]
                result[qid] = {"total_cost": plan["Total Cost"], "plan_rows": plan["Plan Rows"],
                               "relations": plan_relations(plan)}
    finally:
        connection.close()
    write_json_atomic(workspace / request.get("output", "explain.json"), result)


def screen(request: dict) -> None:
    """One plain PostgreSQL run per query under the timeout cap (resumable).

    The action runner aborts on a PostgreSQL timeout, so candidates are screened first and
    only those finishing well under the cap get the measured PG baseline.
    """
    workspace = Path(request["workspace"])
    cap_ms = int(request.get("timeout_ms", 60_000))
    output = workspace / request.get("output", "screen.json")
    result = json.loads(output.read_text()) if output.is_file() else {}
    connection = connect(WORKLOAD, host="127.0.0.1", port=5432, user="neurdb")
    connection.autocommit = True
    try:
        with connection.cursor() as cursor:
            cursor.execute("SET neurqo = off")
            cursor.execute(f"SET statement_timeout = {cap_ms}")
            for index, qid in enumerate(request["query_ids"], start=1):
                if qid in result:
                    continue
                started = time.monotonic()
                try:
                    cursor.execute(query_sql(WORKLOAD, qid))
                    cursor.fetchall()
                    result[qid] = {"status": "ok", "ms": (time.monotonic() - started) * 1000}
                except psycopg2.errors.QueryCanceled:
                    result[qid] = {"status": "timeout", "ms": float(cap_ms)}
                print(f"[screen {index}/{len(request['query_ids'])}] {qid} "
                      f"{result[qid]['status']} {result[qid]['ms']:.1f}ms", flush=True)
                if index % 50 == 0:
                    write_json_atomic(output, result)
    finally:
        connection.close()
    write_json_atomic(output, result)


def collect(request: dict) -> None:
    workspace = Path(request["workspace"])
    config = request.get("action_config_name")
    run_command(runner_command(
        request, experiment=request["experiment"], profiles=request["profiles"],
        query_ids=request["query_ids"], experience_db=request["experience_db"],
        action_config=(workspace / f"action-config-{config}.json") if config else None,
        baseline=Path(request["baseline"]) if request.get("baseline") else None,
        execution_cache="off" if request["profiles"] == "pg" else "read-write",
        **({"replay_group": request["replay_group"]} if request.get("replay_group") else {}),
    ))


def _priced(ms: float) -> dict:
    return {"median_charged_ms": float(ms), "status": "ok", "timeouts": 0,
            "wrong_results": 0, "errors": 0, "split_applied": False}


def simulated_test(request: dict, *, path: Path, checkpoint: Path, window: list[str],
                   costs: dict, baseline: dict, experience_db: str, groups,
                   scale: float) -> dict:
    """Greedy root decisions of ``checkpoint`` priced by the fixed-profile costs."""
    if not path.is_file():
        run_command(trainer_command(
            request, experience_db=experience_db, output=path.with_suffix(".unused.pt"),
            policy_version=f"{request['name']}-test", base_checkpoint=checkpoint,
            replay_ids=window, replay_groups=groups, epochs=1, reward_scale_ms=scale,
            diagnose_output=path,
        ))
    decisions = json.loads(path.read_text())
    learned = {}
    for qid in window:
        fixed = costs.get(qid, {})
        label = decision_profile(decisions.get(qid, {}), fixed)
        learned[qid] = _priced(fixed.get(label, fixed.get("neurqo_none", charged(baseline[qid]))))
    return learned


def decision_profile(decision: dict, fixed: dict) -> str:
    """Fixed profile matching a diagnosed greedy decision (dec, then enum, then adapt).

    Dec 1 is ``query_split``.  Otherwise Enum top5 is ``top5`` and Adapt filter / ajoin
    are ``lip_selective`` / ``aja_conservative`` -- only when that profile was measured,
    so a two-profile study keeps the original split-or-none pricing.
    """
    if decision.get("dec_action") == 1:
        return "query_split"
    if decision.get("enum_action") == 1 and "top5" in fixed:
        return "top5"
    if decision.get("adapt_action") in (1, 3) and "lip_selective" in fixed:
        return "lip_selective"
    if decision.get("adapt_action") == 2 and "aja_conservative" in fixed:
        return "aja_conservative"
    return "neurqo_none"


def reward_scale(baseline: dict, ids) -> float:
    return sum(charged(baseline[q]) for q in ids) / max(len(ids), 1)


def bootstrap(request: dict) -> None:
    baseline = load_summary(Path(request["baseline"]))
    warm = request["query_ids"]
    started = time.monotonic()
    run_command(trainer_command(
        request, experience_db=request["experience_db"], output=Path(request["output"]),
        policy_version=request["policy_version"],
        base_checkpoint=Path(request["initial_checkpoint"]), replay_ids=warm,
        replay_groups=[request["fixed_group"]], epochs=int(request["epochs"]),
        reward_scale_ms=reward_scale(baseline, warm),
    ))
    write_json_atomic(Path(request["output"]).with_suffix(".json"), {
        "query_ids": warm, "epochs": request["epochs"],
        "elapsed_s": time.monotonic() - started,
    })


def fixed_costs(paths, labels=FIXED_LABELS) -> dict[str, dict[str, float]]:
    costs: dict[str, dict[str, float]] = {}
    for path in paths:
        summary = load_summary(Path(path))
        for label, profile in summary.items():
            if label not in labels:
                continue
            for qid, entry in profile["queries"].items():
                costs.setdefault(qid, {})[label] = charged(entry)
    return costs


def _stake_and_regret(costs: dict[str, float], labels) -> tuple[float, float | None]:
    fixed = [costs[label] for label in labels if label in costs]
    stake = (max(fixed) - min(fixed)) if len(fixed) >= 2 else 0.0
    learned = costs.get("learned")
    regret = None if learned is None or not fixed else max(0.0, learned - min(fixed))
    return stake, regret


def _savings(costs: dict[str, float], labels) -> float:
    """Time the best fixed profile saves over the default (``neurqo_none``)."""
    fixed = [costs[label] for label in labels if label in costs]
    if "neurqo_none" not in costs or not fixed:
        return 0.0
    return max(0.0, costs["neurqo_none"] - min(fixed))


class StreamBuffer:
    """Rebuilds a strategy's buffer from the arrivals so far (deterministic replay)."""

    def __init__(self, request: dict, records: dict[str, QueryRecord], explained: dict,
                 warm: list[str], labels):
        self.strategy = request["strategy"]
        self.budget = request.get("budget")
        self.seed = int(request.get("seed", 42))
        self.labels = labels
        self.records = records
        if self.strategy not in CLUSTERED | HISTORY.keys() and self.strategy not in STATELESS:
            raise ValueError(f"unknown strategy {self.strategy}")
        self.risk_fraction = float(request.get("risk_fraction", 1.0))
        self.space = FeatureSpace(
            {name for entry in explained.values() for name in (entry.get("relations") or {})}
        ).fit([explained[q] for q in warm])
        self.vectors = {q: self.space.vector(e) for q, e in explained.items()}
        warm_vectors = [self.vectors[q] for q in warm]
        self.lam = calibrate_lambda(warm_vectors, float(request.get("lambda_scale", 1.0)))
        self.weight = CLUSTERED.get(self.strategy, {}).get("weight", "stake")
        stakes = [self._weight(q) for q in warm]
        self.mean_stake = max(sum(stakes) / max(len(stakes), 1), 1.0)
        self.buffer: ClusterBuffer | None = None
        self.history: HistoryClusters | None = None
        self.inserted = 0

    def _weight(self, qid: str) -> float:
        costs = self.records[qid].costs_ms
        if self.weight == "savings":
            return _savings(costs, self.labels)
        return _stake_and_regret(costs, self.labels)[0]

    def arrival(self, qid: str) -> Arrival:
        _, regret = _stake_and_regret(self.records[qid].costs_ms, self.labels)
        return Arrival(qid, self.records[qid].arrival, self.vectors[qid], self._weight(qid),
                       regret)

    def rebuild(self, order: list[str], losses_by_window: dict, window_of: dict) -> None:
        if self.strategy in HISTORY:
            self.history = HistoryClusters(ODMedoids(
                self.lam, seed=self.seed, weighted=HISTORY[self.strategy]["weighted"],
                mean_stake=self.mean_stake))
            for qid in order:
                self.history.insert(self.arrival(qid))
            return
        if self.strategy not in CLUSTERED:
            return
        options = CLUSTERED[self.strategy]
        odm = ODMedoids(self.lam, seed=self.seed, weighted=options["weighted"],
                        mean_stake=self.mean_stake)
        self.buffer = ClusterBuffer(int(self.budget), odm, population=options["population"],
                                    seed=self.seed)
        for qid in order:
            k = window_of.get(qid, 0)
            losses = {}
            for w in sorted(losses_by_window, key=int):
                if int(w) < k:
                    losses.update(losses_by_window[w])
            self.buffer.losses = losses
            self.buffer.insert(self.arrival(qid))

    def selection(self, seen: list[QueryRecord], window_seed: int, *,
                  risk: dict[str, float] | None = None, exclude=()) -> list[str]:
        if self.strategy in HISTORY:
            return select_replay(self.history, risk or {}, int(self.budget), exclude=exclude,
                                 coverage=HISTORY[self.strategy]["coverage"],
                                 risk_fraction=self.risk_fraction)
        if self.strategy in CLUSTERED:
            return self.buffer.stored()
        return select_queries(seen, self.budget, self.strategy, seed=window_seed)

    def clusters(self) -> int | None:
        for holder in (self.buffer, self.history):
            if holder is not None:
                return len(holder.odm.centers)
        return None


def stream(request: dict) -> None:
    workspace = Path(request["workspace"])
    name = request["name"]
    out = workspace / "online" / name
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path(request["stream"]).read_text())
    baseline_path = Path(request["baseline"])
    baseline = load_summary(baseline_path)
    templates = plan["templates"]
    labels = tuple(request.get("fixed_labels") or FIXED_LABELS)
    costs = fixed_costs(request["fixed_summaries"], labels)
    explained = json.loads(Path(request["explain"]).read_text()) if request.get("explain") else {}
    simulate = bool(request.get("simulate"))
    db = request["seed_experience_db"] if simulate else request["experience_db"]
    if not Path(db).exists():
        shutil.copy2(request["seed_experience_db"], db)
        os.chmod(db, 0o644)
    online_group = f"{name}:online"
    groups = [request["fixed_group"]] if simulate else [request["fixed_group"], online_group]
    scale = reward_scale(baseline, plan["warm"])
    trigger = RetrainTrigger(
        regret_threshold=float(request.get("regret_threshold", 0.25)),
        max_skip=int(request.get("max_skip", 4)),
        signals=tuple(request.get("trigger_signals") or ("shift", "regret", "periodic")),
    ) if request.get("trigger") else None
    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {
        "window": 0, "checkpoint": request["start_checkpoint"], "learned_ms": {},
        "losses": {}, "last_retrain": 0, "reference": "warm", "batch": [],
    }
    records: dict[str, QueryRecord] = {}
    window_of: dict[str, int] = {}
    order: list[str] = []
    for arrival, qid in enumerate(plan["warm"]):
        records[qid] = QueryRecord(qid, arrival, templates[qid], charged(baseline[qid]),
                                   dict(costs.get(qid, {})))
        window_of[qid] = 0
        order.append(qid)
    arrival = len(order)
    for k, window in enumerate(plan["windows"], start=1):
        for qid in window:
            records[qid] = QueryRecord(qid, arrival, templates[qid], charged(baseline[qid]),
                                       dict(costs.get(qid, {})))
            window_of[qid] = k
            arrival += 1
            if qid in state["learned_ms"]:
                records[qid].costs_ms["learned"] = state["learned_ms"][qid]
    diagnosed = request["strategy"] in HISTORY
    manager = StreamBuffer(request, records, explained, plan["warm"], labels) \
        if (request["strategy"] in CLUSTERED or diagnosed or trigger) else None
    reference_ids = list(plan["warm"]) if state["reference"] == "warm" else state["reference"]
    batch: list[str] = list(state["batch"])
    for k, window in enumerate(plan["windows"], start=1):
        if k <= state["window"]:
            order.extend(window)
            continue
        checkpoint = Path(state["checkpoint"])
        experiment = f"{name}-w{k:03d}"
        policy = f"{name}-policy-{k - 1:03d}"
        test_started = time.monotonic()
        if simulate:
            (out / "tests").mkdir(exist_ok=True)
            learned = simulated_test(
                request, path=out / "tests" / f"w{k:03d}.json", checkpoint=checkpoint,
                window=window, costs=costs, baseline=baseline, experience_db=db,
                groups=groups, scale=scale)
        else:
            run_command(runner_command(
                request, experiment=experiment, profiles="learned", query_ids=window,
                experience_db=db, baseline=baseline_path, replay_group=online_group,
                model_path=checkpoint, policy_version=policy, inference_mode="deterministic",
                model_method="standardmdp_rl", model_hidden=128, model_device="cpu",
                model_neurqo_src=ROOT / "src", protocol="random", fold="a", role="test",
            ))
            learned = load_summary(report_root(workspace) / experiment / "summary.json")
            learned = next(iter(learned.values()))["queries"]
        test_s = time.monotonic() - test_started
        for qid in window:
            state["learned_ms"][qid] = records[qid].costs_ms["learned"] = charged(learned[qid])
        metrics = workload_metrics(learned, {q: baseline[q] for q in window})
        order.extend(window)
        batch.extend(window)
        seen = [records[q] for q in order]
        buffer_s = time.monotonic()
        if manager is not None:
            manager.rebuild(order, state["losses"], window_of)
        selected = [] if request["strategy"] == "frozen" or diagnosed else (
            manager.selection(seen, int(request.get("seed", 42)) + k) if manager is not None
            else select_queries(seen, request.get("budget"), request["strategy"],
                                seed=int(request.get("seed", 42)) + k))
        buffer_s = time.monotonic() - buffer_s
        # The trigger tests the newest window (earlier windows were tested when they arrived;
        # pooling them with the new one dilutes a shift) against the last training batch.
        window_stake = sum(_stake_and_regret(records[q].costs_ms, labels)[0] for q in window)
        window_regret = sum(_stake_and_regret(records[q].costs_ms, labels)[1] or 0.0 for q in window)
        retrain, reasons = (request["strategy"] != "frozen"), []
        if trigger is not None and retrain:
            retrain, reasons = trigger.decide(
                current=[manager.vectors[q] for q in window],
                reference=[manager.vectors[q] for q in reference_ids],
                window_regret_ms=window_regret, window_stake_ms=window_stake,
                skipped=k - 1 - state["last_retrain"],
                last_reasons=state.get("last_reasons", []),
            )
            # Cold start: the bootstrap model has seen only the warm-up queries, so the first
            # ``warmup_retrain`` windows retrain without waiting for the detector.
            if not retrain and k <= int(request.get("warmup_retrain", 0)):
                retrain, reasons = True, ["warmup"]
        diagnose_s = 0.0
        # ``checkpoint`` served this window; ``train_base`` is the model the next retrain
        # starts from (they differ only after a rollback with rollback_base="latest").
        served = checkpoint
        train_base = Path(state.get("train_base") or checkpoint)
        rollback_windows = int(request.get("rollback_windows", 0))
        previous = state.get("previous_checkpoint")
        if (rollback_windows and previous and previous != str(checkpoint)
                and k - int(state.get("deployed_at", k)) < rollback_windows
                and not (request.get("rollback_skip_shift") and "shift" in reasons)):
            # Rollback guard: a retrain can flip the policy towards expensive actions.  In the
            # first windows after a deployment, price the previous model's greedy decisions on
            # this window with the measured profile costs; restore it if the new model was
            # clearly slower here.  With rollback_skip_shift the guard stays off when this
            # window is a detected shift (the previous model was fit to the old workload).
            started = time.monotonic()
            (out / "guard").mkdir(exist_ok=True)
            before = simulated_test(
                request, path=out / "guard" / f"w{k:03d}.json", checkpoint=Path(previous),
                window=window, costs=costs, baseline=baseline, experience_db=db,
                groups=groups, scale=scale)
            diagnose_s += time.monotonic() - started
            previous_ms = sum(charged(before[q]) for q in window)
            current_ms = sum(charged(learned[q]) for q in window)
            if current_ms > previous_ms * (1.0 + float(request.get("rollback_margin", 0.1))):
                checkpoint = Path(previous)
                if request.get("rollback_base", "previous") == "previous":
                    train_base = checkpoint
                state["previous_checkpoint"] = None
                reasons = list(reasons) + ["rollback"]
        if not rollback_windows:
            train_base = checkpoint
        if diagnosed and retrain and k < len(plan["windows"]):
            # Diagnose the whole history (minus the batch, which is trained anyway) with
            # the current model, then select the replay set from the risk.
            diagnosis_path = out / "diagnosis" / f"w{k:03d}.json"
            diagnosis_path.parent.mkdir(exist_ok=True)
            in_batch = set(batch)
            history_ids = [q for q in order if q not in in_batch]
            started = time.monotonic()
            stakes_path = None
            if request.get("diagnose_bound"):
                # risk <= stake: diagnose in decreasing stake, stop when none can enter the top m
                stakes_path = diagnosis_path.with_suffix(".stakes.json")
                write_json_atomic(stakes_path, {q: manager.arrival(q).stake_ms for q in history_ids})
            if not diagnosis_path.is_file():
                run_command(trainer_command(
                    request, experience_db=db, output=diagnosis_path.with_suffix(".unused.pt"),
                    policy_version=f"{name}-diagnose-{k:03d}", base_checkpoint=train_base,
                    replay_ids=history_ids, replay_groups=groups, epochs=1,
                    reward_scale_ms=scale, diagnose_output=diagnosis_path,
                    diagnose_stakes=stakes_path,
                    diagnose_top=int(request["budget"]) if stakes_path else None,
                    diagnose_cache=(diagnosis_path.parent / "targets.pkl"
                                    if request.get("diagnose_cache") else None),
                ))
            diagnose_s = time.monotonic() - started
            risk = {q: float(v["risk_ms"]) for q, v in
                    json.loads(diagnosis_path.read_text()).items()}
            started = time.monotonic()
            selected = manager.selection(seen, int(request.get("seed", 42)) + k,
                                         risk=risk, exclude=batch)
            buffer_s += time.monotonic() - started
        # ``train_recent_windows`` bounds the fresh part of the training set to the newest
        # windows; older arrivals since the last retrain are represented by the buffer.
        recent = int(request.get("train_recent_windows", 0))
        fresh = [q for q in batch if window_of[q] > k - recent] if recent else batch
        train_ids = [] if not retrain else sorted(
            set(fresh) | set(selected), key=lambda q: records[q].arrival)
        retrain_s = 0.0
        next_checkpoint = checkpoint
        retrained = bool(train_ids) and k < len(plan["windows"])
        if retrained:
            next_checkpoint = out / "checkpoints" / f"w{k:03d}.pt"
            next_checkpoint.parent.mkdir(exist_ok=True)
            loss_path = out / "losses" / f"w{k:03d}.json" if request["strategy"] == "lwp" else None
            if loss_path is not None:
                loss_path.parent.mkdir(exist_ok=True)
            started = time.monotonic()
            run_command(trainer_command(
                request, experience_db=db, output=next_checkpoint,
                policy_version=f"{name}-policy-{k:03d}", base_checkpoint=train_base,
                replay_ids=train_ids, replay_groups=groups,
                epochs=int(request["retrain_epochs"]), reward_scale_ms=scale,
                query_loss_output=loss_path,
            ))
            retrain_s = time.monotonic() - started
            if loss_path is not None:
                state["losses"][str(k)] = json.loads(loss_path.read_text())
            reference_ids, batch = list(train_ids), []   # shift reference = training set
            state["last_retrain"] = k
            state["last_reasons"] = list(reasons)
            if rollback_windows:
                state["previous_checkpoint"], state["deployed_at"] = str(checkpoint), k + 1
            elif request.get("prune_checkpoints") and checkpoint.parent == next_checkpoint.parent:
                checkpoint.unlink(missing_ok=True)   # keep only the newest (resume point)
        entry = {
            "window": k, "phase": plan["phase_of_window"][k - 1], "strategy": request["strategy"],
            "trigger": bool(trigger), "budget": request.get("budget"), "queries": len(window),
            "pg_ms": sum(charged(baseline[q]) for q in window),
            "learned_ms": sum(charged(learned[q]) for q in window),
            "best_fixed_ms": sum(min(costs[q][l] for l in labels if l in costs.get(q, {}))
                                 for q in window if costs.get(q)),
            "split_ms": sum(costs.get(q, {}).get("query_split", float("nan")) for q in window),
            "ws": metrics["workload_speedup"], "gs": metrics["geometric_mean_speedup"],
            "valid": metrics["valid"], "test_s": test_s, "retrain_s": retrain_s,
            "diagnose_s": diagnose_s, "buffer_s": buffer_s, "retrained": retrained, "reasons": reasons,
            "train_queries": len(train_ids), "buffer_queries": len(selected),
            "seen_queries": len(seen), "clusters": manager.clusters() if manager else None,
            "buffer_templates": len({records[q].template for q in selected}),
            "checkpoint": str(served), "selected": selected,
        }
        with (out / "windows.jsonl").open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
        if retrained:
            train_base = next_checkpoint
        state.update({"window": k, "checkpoint": str(next_checkpoint), "train_base": str(train_base),
                      "reference": reference_ids, "batch": batch})
        write_json_atomic(state_path, state)


OPERATIONS = {"prepare": prepare, "explain": explain, "screen": screen, "collect": collect,
              "bootstrap": bootstrap, "stream": stream}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args(argv)
    request = json.load(sys.stdin)
    global WORKLOAD
    WORKLOAD = request.get("workload", WORKLOAD)
    if Path(request["workspace"]).resolve() != args.workspace.resolve():
        raise ValueError("request workspace mismatch")
    os.environ["NEURQO_LOCAL_RUNTIME"] = "1"
    os.environ["NEURQO_WORKLOAD_CENTER_ANALYSIS"] = str(args.workspace / "compatibility.json")
    os.chdir(ROOT)
    lock_path = args.workspace / "online.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        OPERATIONS[request["operation"]](request)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
