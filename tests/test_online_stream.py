"""Offline end-to-end check of the prequential stream driver (no database).

The runner and trainer are replaced by fakes that write the files the driver
reads, so the windows, buffer selections, retrain decisions and resume logic
are exercised exactly as in a real run.
"""

import json
import random

import pytest

from benchmarking import online_stream


def _entry(ms):
    return {"median_charged_ms": float(ms), "status": "ok", "timeouts": 0,
            "wrong_results": 0, "errors": 0, "split_applied": False}


@pytest.fixture
def stream_setup(tmp_path, monkeypatch):
    rng = random.Random(0)
    templates = {}
    explained = {}
    baseline = {}
    fixed = {"neurqo_none": {"queries": {}}, "query_split": {"queries": {}}}
    ids = [f"q{i:03d}" for i in range(60)]
    for i, qid in enumerate(ids):
        group = "A" if i < 30 else "B"           # drift: second half uses other relations
        templates[qid] = f"t{group}{i % 3}"
        rels = {"posts": {"count": 1, "rows": rng.uniform(10, 1e4)}}
        if group == "B":
            rels["votes"] = {"count": 1, "rows": rng.uniform(10, 1e5)}
        explained[qid] = {"total_cost": rng.uniform(1e3, 1e6), "plan_rows": 1, "relations": rels}
        pg = rng.uniform(50, 5000)
        baseline[qid] = _entry(pg)
        fixed["neurqo_none"]["queries"][qid] = _entry(pg * rng.uniform(0.8, 1.2))
        fixed["query_split"]["queries"][qid] = _entry(pg * rng.uniform(0.2, 1.5))
    plan = {
        "warm": ids[:10],
        "windows": [ids[10 + 10 * k: 20 + 10 * k] for k in range(5)],
        "phase_of_window": [1, 1, 2, 2, 3],
        "templates": templates,
    }
    for name, payload in (("plan.json", plan), ("baseline.json", baseline),
                          ("fixed.json", fixed), ("explain.json", explained)):
        (tmp_path / name).write_text(json.dumps(payload))
    (tmp_path / "seed.sqlite").write_text("")
    (tmp_path / "start.pt").write_text("")
    calls = []

    def fake_run(command):
        calls.append(command)
        module = command[2]
        if module == "benchmarking.action_runner":
            experiment = command[command.index("--experiment-id") + 1]
            qids = [command[i + 1] for i, v in enumerate(command) if v == "--query-id"]
            out = tmp_path / "reports" / "stats_online" / experiment
            out.mkdir(parents=True, exist_ok=True)
            queries = {q: _entry(baseline[q]["median_charged_ms"] * 0.7) for q in qids}
            (out / "summary.json").write_text(json.dumps({"learned": {"queries": queries}}))
        elif "--diagnose-output" in command:
            qids = [command[i + 1] for i, v in enumerate(command) if v == "--replay-query-id"]
            path = command[command.index("--diagnose-output") + 1]
            with open(path, "w") as handle:
                json.dump({q: {"dec": float(i % 5) * 10, "risk_ms": float(i % 5) * 10,
                               "dec_action": i % 2} for i, q in enumerate(qids)}, handle)
        else:
            output = command[command.index("--output") + 1]
            open(output, "w").close()
            if "--query-loss-output" in command:
                qids = [command[i + 1] for i, v in enumerate(command) if v == "--replay-query-id"]
                path = command[command.index("--query-loss-output") + 1]
                with open(path, "w") as handle:
                    json.dump({q: (i % 7) / 7 + 0.1 for i, q in enumerate(qids)}, handle)

    monkeypatch.setattr(online_stream, "run_command", fake_run)

    def request(strategy, **extra):
        return {
            "operation": "stream", "workspace": str(tmp_path), "name": f"s_{strategy}",
            "stream": str(tmp_path / "plan.json"), "baseline": str(tmp_path / "baseline.json"),
            "fixed_summaries": [str(tmp_path / "fixed.json")],
            "explain": str(tmp_path / "explain.json"),
            "experience_db": str(tmp_path / f"{strategy}.sqlite"),
            "seed_experience_db": str(tmp_path / "seed.sqlite"),
            "fixed_group": "fixed", "start_checkpoint": str(tmp_path / "start.pt"),
            "ai_port": 1, "strategy": strategy, "budget": 8, "retrain_epochs": 4, **extra,
        }

    return tmp_path, request, calls


def _windows(tmp_path, name):
    lines = (tmp_path / "online" / name / "windows.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


@pytest.mark.parametrize("strategy", ["fifo", "keep_all", "cbp", "lwp", "w_cbp", "s_cbp", "w_regret"])
def test_stream_runs_every_strategy(stream_setup, strategy):
    tmp_path, request, calls = stream_setup
    online_stream.stream(request(strategy))
    windows = _windows(tmp_path, f"s_{strategy}")
    assert [w["window"] for w in windows] == [1, 2, 3, 4, 5]
    assert all(abs(w["ws"] - 1 / 0.7) < 1e-9 for w in windows)
    # every window but the last retrains on the current batch plus the buffer
    assert [w["retrained"] for w in windows] == [True] * 4 + [False]
    for w in windows[:4]:
        assert w["train_queries"] >= w["queries"]
        if strategy != "keep_all":
            assert w["buffer_queries"] <= 8
    trainer = [c for c in calls if c[2] == "training.experience_trainer"]
    assert len(trainer) == 4
    assert ("--query-loss-output" in trainer[0]) == (strategy == "lwp")


@pytest.mark.parametrize("strategy", ["risk", "risk_uw", "risk_nocov"])
def test_risk_strategies_diagnose_history_before_retraining(stream_setup, strategy):
    tmp_path, request, calls = stream_setup
    online_stream.stream(request(strategy))
    windows = _windows(tmp_path, f"s_{strategy}")
    assert [w["retrained"] for w in windows] == [True] * 4 + [False]
    trainer = [c for c in calls if c[2] == "training.experience_trainer"]
    diagnose = [c for c in trainer if "--diagnose-output" in c]
    assert len(diagnose) == 4 and len(trainer) == 8
    for k, (command, w) in enumerate(zip(diagnose, windows), start=1):
        replay = [command[i + 1] for i, v in enumerate(command) if v == "--replay-query-id"]
        # the whole history except the current batch (this window) is diagnosed
        assert len(replay) == 10 + 10 * (k - 1)
        assert not set(replay) & set(w["selected"]) - set(replay)
        assert 0 < w["buffer_queries"] <= 8
        assert w["train_queries"] == w["queries"] + w["buffer_queries"]
        assert w["clusters"] >= 1


def test_trigger_skips_retraining_without_shift_or_regret(stream_setup):
    tmp_path, request, calls = stream_setup
    online_stream.stream(request("w_regret", trigger=True, regret_threshold=10.0, max_skip=3))
    windows = _windows(tmp_path, "s_w_regret")
    retrained = [w["retrained"] for w in windows]
    assert retrained.count(True) < 4
    for w in windows:
        if w["retrained"]:
            assert w["reasons"]


def test_warmup_retrain_overrides_a_quiet_detector(stream_setup):
    tmp_path, request, calls = stream_setup
    online_stream.stream(request("cbp", trigger=True, trigger_signals=["periodic"], max_skip=10,
                                 warmup_retrain=2))
    windows = _windows(tmp_path, "s_cbp")
    assert [w["retrained"] for w in windows] == [True, True, False, False, False]
    assert [w["reasons"] for w in windows[:2]] == [["warmup"], ["warmup"]]


@pytest.mark.parametrize("recent", [0, 1])
def test_train_recent_windows_bounds_the_fresh_part(stream_setup, recent):
    tmp_path, request, calls = stream_setup
    plan = json.loads((tmp_path / "plan.json").read_text())
    online_stream.stream(request("cbp", trigger=True, trigger_signals=["periodic"], max_skip=2,
                                 train_recent_windows=recent))
    windows = _windows(tmp_path, "s_cbp")
    assert [w["retrained"] for w in windows] == [False, True, False, True, False]
    trainer = [c for c in calls if c[2] == "training.experience_trainer"]
    for command, k in zip(trainer, (2, 4)):
        replay = {command[i + 1] for i, v in enumerate(command) if v == "--replay-query-id"}
        fresh = replay - set(windows[k - 1]["selected"])
        newest, older = set(plan["windows"][k - 1]), set(plan["windows"][k - 2])
        assert newest <= replay
        if recent:   # only the newest window is replayed in full; older ones via the buffer
            assert fresh <= newest
        else:        # every window since the last retrain is replayed
            assert older <= replay


def test_frozen_never_retrains(stream_setup):
    tmp_path, request, calls = stream_setup
    online_stream.stream(request("frozen"))
    assert not any(w["retrained"] for w in _windows(tmp_path, "s_frozen"))
    assert not [c for c in calls if c[2] == "training.experience_trainer"]


def test_stream_resumes_after_interruption(stream_setup, monkeypatch):
    tmp_path, request, calls = stream_setup
    original = online_stream.run_command
    count = {"n": 0}

    def flaky(command):
        if command[2] == "benchmarking.action_runner":
            count["n"] += 1
            if count["n"] == 3:
                raise RuntimeError("interrupted")
        original(command)

    monkeypatch.setattr(online_stream, "run_command", flaky)
    with pytest.raises(RuntimeError):
        online_stream.stream(request("w_regret"))
    monkeypatch.setattr(online_stream, "run_command", original)
    online_stream.stream(request("w_regret"))
    windows = _windows(tmp_path, "s_w_regret")
    assert [w["window"] for w in windows] == [1, 2, 3, 4, 5]


def test_screen_records_timeouts_and_resumes(tmp_path, monkeypatch):
    executed = []

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql):
            if sql.startswith("SET"):
                return
            executed.append(sql)
            if "slow" in sql:
                raise online_stream.psycopg2.errors.QueryCanceled("timeout")

        def fetchall(self):
            return [(1,)]

    class Connection:
        autocommit = False

        def cursor(self):
            return Cursor()

        def close(self):
            pass

    monkeypatch.setattr(online_stream, "connect", lambda *a, **k: Connection())
    monkeypatch.setattr(online_stream, "query_sql", lambda workload, qid: f"SELECT {qid}")
    (tmp_path / "screen.json").write_text(json.dumps({"done": {"status": "ok", "ms": 5.0}}))
    online_stream.screen({"workspace": str(tmp_path), "query_ids": ["done", "fast", "slow"],
                          "timeout_ms": 1000})
    result = json.loads((tmp_path / "screen.json").read_text())
    assert executed == ["SELECT fast", "SELECT slow"]       # 'done' resumed, not re-run
    assert result["fast"]["status"] == "ok"
    assert result["slow"] == {"status": "timeout", "ms": 1000.0}


def test_simulate_prices_greedy_decisions_without_execution(stream_setup):
    tmp_path, request, calls = stream_setup
    online_stream.stream(request("risk", simulate=True))
    windows = _windows(tmp_path, "s_risk")
    assert [w["window"] for w in windows] == [1, 2, 3, 4, 5]
    assert not [c for c in calls if c[2] == "benchmarking.action_runner"]
    fixed = json.loads((tmp_path / "fixed.json").read_text())
    plan = json.loads((tmp_path / "plan.json").read_text())
    window = plan["windows"][0]
    # odd positions choose split (decision 1), even positions stay unsplit
    expected = sum(fixed["query_split" if i % 2 else "neurqo_none"]["queries"][q]["median_charged_ms"]
                   for i, q in enumerate(window))
    assert abs(windows[0]["learned_ms"] - expected) < 1e-6
    trainer = [c for c in calls if c[2] == "training.experience_trainer"]
    assert all(c[c.index("--experience-db") + 1].endswith("seed.sqlite") for c in trainer)
    assert all("s_risk:online" not in c for c in trainer)


def test_prune_checkpoints_keeps_only_the_newest(stream_setup):
    tmp_path, request, calls = stream_setup
    online_stream.stream(request("fifo", prune_checkpoints=True))
    kept = sorted(p.name for p in (tmp_path / "online" / "s_fifo" / "checkpoints").glob("*.pt"))
    assert kept == ["w004.pt"]
    assert (tmp_path / "start.pt").exists()


def test_bounded_diagnosis_passes_stakes_and_budget(stream_setup):
    tmp_path, request, calls = stream_setup
    online_stream.stream(request("risk", diagnose_bound=True))
    diagnose = [c for c in calls if "--diagnose-output" in c]
    assert diagnose and all(c[c.index("--diagnose-top") + 1] == "8" for c in diagnose)
    stakes = json.loads(open(diagnose[0][diagnose[0].index("--diagnose-stakes") + 1]).read())
    replay = [diagnose[0][i + 1] for i, v in enumerate(diagnose[0]) if v == "--replay-query-id"]
    assert set(stakes) == set(replay) and all(v >= 0 for v in stakes.values())


def test_savings_weight_ignores_how_badly_the_worst_action_fails():
    labels = ("neurqo_none", "query_split", "top5")
    # top5 times out (charged 5x): stake is dominated by it, savings only by none - best
    costs = {"neurqo_none": 10.0, "query_split": 4.0, "top5": 50.0, "learned": 3.0}
    assert online_stream._stake_and_regret(costs, labels)[0] == 46.0
    assert online_stream._savings(costs, labels) == 6.0
    assert online_stream._savings({"neurqo_none": 2.0, "query_split": 5.0}, labels) == 0.0
    assert online_stream._savings({"query_split": 5.0}, labels) == 0.0


def test_decision_profile_prices_five_actions_and_keeps_two_profile_behaviour():
    five = {k: 1.0 for k in ("neurqo_none", "query_split", "top5", "lip_selective", "aja_conservative")}
    two = {"neurqo_none": 1.0, "query_split": 2.0}
    assert online_stream.decision_profile({"dec_action": 1, "enum_action": 1}, five) == "query_split"
    assert online_stream.decision_profile({"dec_action": 0, "enum_action": 1}, five) == "top5"
    assert online_stream.decision_profile({"adapt_action": 1}, five) == "lip_selective"
    assert online_stream.decision_profile({"adapt_action": 3}, five) == "lip_selective"
    assert online_stream.decision_profile({"adapt_action": 2}, five) == "aja_conservative"
    assert online_stream.decision_profile({}, five) == "neurqo_none"
    # two measured profiles: only the Dec decision matters (original simulator)
    assert online_stream.decision_profile({"enum_action": 1, "adapt_action": 2}, two) == "neurqo_none"
    assert online_stream.decision_profile({"dec_action": 1}, two) == "query_split"


def test_rollback_guard_restores_the_previous_model(stream_setup):
    tmp_path, request, calls = stream_setup
    # margin -0.99: the new model always looks slower than the previous one -> roll back
    online_stream.stream(request("fifo", rollback_windows=1, rollback_margin=-0.99))
    windows = _windows(tmp_path, "s_fifo")
    out = tmp_path / "online" / "s_fifo"
    assert "rollback" not in windows[0]["reasons"]          # nothing deployed yet
    assert all("rollback" in w["reasons"] for w in windows[1:])
    assert windows[1]["checkpoint"] == str(out / "checkpoints" / "w001.pt")   # served model
    trainer = [c for c in calls if c[2] == "training.experience_trainer" and "--output" in c
               and "--diagnose-output" not in c]
    bases = [c[c.index("--base-checkpoint") + 1] for c in trainer]
    # every retrain after the first starts again from the restored model
    assert bases == [str(tmp_path / "start.pt")] * 4
    guard = [c for c in calls if "--diagnose-output" in c]
    assert len(guard) == 4 and all(c[c.index("--base-checkpoint") + 1] == str(tmp_path / "start.pt")
                                   for c in guard)


def test_rollback_guard_keeps_a_model_that_is_not_slower(stream_setup):
    tmp_path, request, calls = stream_setup
    online_stream.stream(request("fifo", rollback_windows=2, rollback_margin=100.0))
    windows = _windows(tmp_path, "s_fifo")
    assert not any("rollback" in w["reasons"] for w in windows)
    out = tmp_path / "online" / "s_fifo"
    assert [w["checkpoint"] for w in windows[1:]] == [
        str(out / "checkpoints" / f"w{k:03d}.pt") for k in range(1, 5)]
    assert windows[1]["diagnose_s"] >= 0.0


def test_rollback_latest_keeps_the_training_lineage(stream_setup):
    tmp_path, request, calls = stream_setup
    online_stream.stream(request("fifo", rollback_windows=1, rollback_margin=-0.99,
                                 rollback_base="latest"))
    windows = _windows(tmp_path, "s_fifo")
    ckpt = tmp_path / "online" / "s_fifo" / "checkpoints"
    assert all("rollback" in w["reasons"] for w in windows[1:])
    trainer = [c for c in calls if c[2] == "training.experience_trainer" and "--output" in c
               and "--diagnose-output" not in c]
    bases = [c[c.index("--base-checkpoint") + 1] for c in trainer]
    # serving rolls back, but every retrain continues from the newest model
    assert bases == [str(tmp_path / "start.pt")] + [str(ckpt / f"w{k:03d}.pt") for k in range(1, 4)]
    assert [w["checkpoint"] for w in windows[1:]] == [str(ckpt / f"w{k:03d}.pt") for k in range(1, 5)]
