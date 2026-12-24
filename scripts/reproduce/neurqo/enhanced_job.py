#!/usr/bin/env python3
"""Train and evaluate representation variants on frozen execution caches."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from benchmarking.execution_cache import read_jsonl_since
from benchmarking.local_runtime import enabled as local_runtime_enabled
from benchmarking.policy_server import DockerLearnedPolicyServer
from experience.store import ExperienceStore, content_hash
from model.encoders.query_graph import CatalogInfo
from model.policy.action_space import ADAPT_LABELS
from model.policy.hierarchical_actor_critic import (
    ADAPT_AJOIN_VARIANTS, HACNetwork, _policy_outputs,
)
from optimization.actions import (
    _semantic_action,
    load_jsonl,
    model_input_hash,
    semantic_policy_trajectory,
    timeout_charged_runtime_ms,
    validate_policy_state_contract,
)
from optimization.naming import ResultDictReader
from runtime.action_server import (
    HierarchicalPolicyController,
    _decide_adapt,
    _decide_dec,
    _decide_enum,
    _decide_sched,
)
from scripts.reproduce.neurqo.run import (
    DATASETS,
    DEFAULT_OUTPUT,
    MODEL_ROOT,
    PROTOCOL_DIRS,
    REPO,
    WORKLOAD_DATABASES,
    actions_json,
    execute_sql_once,
    load_query_sql,
    policy_inference_ms,
    split_folds,
)
from training.experience_trainer import (
    collect_replay_targets,
    load_model_checkpoint,
    replay_policy_update,
    save_checkpoint_atomic,
)

VARIANTS = ("feature", "encoder", "both")
ENCODER_ONLY_VARIANT = "batched_encoder"
PREDICATE_VARIANTS = ("predicate_summary", "predicate_distribution")
REPLAY_VARIANTS = ("replay_full", "replay_gap", "replay_coverage")
ADAPT_STATS_VARIANT = "adapt_stats"
ADAPT_ONLY_VARIANTS = (ADAPT_STATS_VARIANT, *ADAPT_AJOIN_VARIANTS)
STATEMENT_TIMEOUT_MS = 60_000
# This SQL orders by count alone before LIMIT; tied rows can cross the boundary.
HISTORICAL_TIED_LIMIT_CASES = {("STACK", "q13_935e2051")}
DECIDERS = {
    "dec": _decide_dec, "sched": _decide_sched,
    "enum": _decide_enum, "adapt": _decide_adapt,
}


def build_variant(base, variant, device):
    model = HACNetwork(hidden=128, enhanced_variant=variant).to(device)
    missing, unexpected = model.load_state_dict(
        base.state_dict(), strict=False)
    expected = {f"encoder.feature_gates.{phase}" for phase in (
        "dec", "enum", "adapt")}
    if variant in {"encoder", ENCODER_ONLY_VARIANT}:
        expected.clear()
    if variant in PREDICATE_VARIANTS:
        expected = {
            name for name in model.state_dict()
            if name.startswith("encoder.graph_encoder.predicate_")
        }
    if variant in (*ADAPT_ONLY_VARIANTS, "batched_adapt"):
        expected = {
            name for name in model.state_dict() if name.startswith("encoder.adapt_stats_adapter.")
        }
    if variant in {"encoder", "both"}:
        expected.add("encoder.plan_encoder.role_proj.weight")
    if unexpected or set(missing) != expected:
        raise RuntimeError(
            f"unexpected representation change: {missing}, {unexpected}")
    return model


def replay_query(controller, candidates):
    """Match only complete executions, with the released earliest-hit rule."""
    predictions = {}
    for row in sorted(candidates, key=lambda r: (r["created_at_ms"], r["cache_id"])):
        if all(matches(controller, item, predictions) for item in row["trajectory"]):
            return row
    return None


def matches(controller, item, predictions):
    phase, state = item["phase"], item["state"]
    key = model_input_hash(state)
    if key not in predictions:
        action = DECIDERS[phase](state, controller.predict(state))
        predictions[key] = _semantic_action(phase, action)
    return predictions[key] == item["action"]


def score_recorded_decisions(model, targets, device):
    """Measure regret only where the predicted action has a comparable label."""
    output = {}
    model.eval()
    with torch.inference_mode():
        for phase, rows in targets.items():
            covered = correct = 0
            regret_ms = 0.0
            for start in range(0, len(rows), 64):
                chunk = rows[start:start + 64]
                hidden = model.encode_batch(
                    chunk, np.arange(len(chunk)), device)
                logits, _ = _policy_outputs(model, hidden, phase)
                masks = torch.as_tensor(
                    np.stack([row.mask for row in chunk]), device=device)
                if phase == "adapt" and model.enhanced_variant in ADAPT_AJOIN_VARIANTS:
                    scores = [
                        model.adapt_logits(h, row.state, mask, device)
                        for h, row, mask in zip(hidden, chunk, masks)
                    ]
                    logits, masks = map(torch.stack, zip(*scores))
                actions = logits.masked_fill(
                    masks <= 0.0, -torch.inf).argmax(1).tolist()
                for row, action in zip(chunk, actions):
                    if action in row.action_costs_ms:
                        covered += 1
                        reference = min(row.action_costs_ms.values())
                        cost = row.action_costs_ms[action]
                        correct += cost == reference
                        regret_ms += cost - reference
            output[phase] = dict(
                total=len(rows), covered=covered, best=correct,
                mean_regret_ms=regret_ms / covered if covered else None,
            )
    return output


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def pg_rows(path, dataset):
    with path.open(newline="") as handle:
        return {
            Path(row["sql_path"]).stem: row
            for row in csv.DictReader(handle)
            if row["dataset"] == dataset and row["method"] == "PostgreSQL"
        }


def reference_hashes(store, dataset, query_id, sql_hash, pg_row):
    if pg_row["result_hash"]:
        return {pg_row["result_hash"]}
    unique = store.expected_result_hash(sql_hash)
    if unique:
        return {unique}
    if (dataset, query_id) not in HISTORICAL_TIED_LIMIT_CASES:
        raise RuntimeError(f"{query_id}: no unique recorded result hash")
    return {
        row[0]
        for row in store.db.execute(
            "SELECT DISTINCT result_hash FROM replay_cache "
            "WHERE sql_hash=? AND status='ok' AND result_hash IS NOT NULL",
            (sql_hash,),
        )
    }


def fit_adapt_statistics(model, targets, device, *, epochs, lr):
    """Learn a small residual from measured action costs; freeze the released policy."""
    model.requires_grad_(False)
    adapter = model.encoder.adapt_stats_adapter.requires_grad_(True)
    with torch.no_grad():
        encoded = torch.stack([
            model.encode_state_obj(row.state, device) for row in targets
        ])
        features = torch.stack([
            model.encoder.adapt_statistics(row.state, device) for row in targets
        ])
        anchor = model.adapt_actor(encoded)
        costs = torch.full_like(anchor, float("nan"))
        for i, row in enumerate(targets):
            for action, runtime in row.action_costs_ms.items():
                costs[i, action] = math.log(max(runtime, 0.01))
        # Optimize relative latency only for actions measured on the same state.
        pairs = torch.triu_indices(costs.shape[1], costs.shape[1], offset=1, device=device)
        if model.enhanced_variant in ADAPT_AJOIN_VARIANTS:
            filter_enabled = torch.tensor(
                [label.startswith("filter_") for label in ADAPT_LABELS], device=device
            )
            pairs = pairs[:, filter_enabled[pairs[0]] == filter_enabled[pairs[1]]]
        left, right = pairs
        delta = costs[:, right] - costs[:, left]
        measured = delta.isfinite()
        delta = delta.nan_to_num().clamp(-3, 3)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=lr, weight_decay=1e-4)
    loss_value = 0.0
    for _ in range(epochs):
        for idx in np.array_split(np.random.permutation(len(targets)), math.ceil(len(targets) / 64)):
            residual = torch.nn.functional.linear(adapter(features[idx]), model.adapt_actor.weight)
            scores = anchor[idx] + residual
            predicted = scores[:, left] - scores[:, right]
            errors = torch.nn.functional.smooth_l1_loss(predicted, delta[idx], reduction="none")
            valid = measured[idx]
            if not valid.any():
                continue
            loss = errors[valid].mean() + 0.25 * residual.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_value = float(loss.item())
    return loss_value, optimizer


def read_only_enable_checkpoint(base_path, output_path, dataset):
    """Evaluate an enable-only mask over the previously fitted AJoin residual."""
    checkpoint = torch.load(base_path, map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    if metadata["enhanced_variant"] != "adapt_ajoin_stats" or metadata["workload"] != dataset:
        raise ValueError(f"not a fitted AJoin checkpoint for {dataset}: {base_path}")
    metadata["enhanced_variant"] = "adapt_enable_ajoin_stats"
    metadata["residual_checkpoint"] = str(base_path)
    save_checkpoint_atomic(output_path, checkpoint)


def offline(args):
    spec = DATASETS[args.dataset]
    adapt_only = all(variant in ADAPT_ONLY_VARIANTS for variant in args.variants)
    device = torch.device(args.device)
    catalog = CatalogInfo(args.catalog)
    torch.set_num_threads(1)
    pg = {q: float(row["runtime_ms"])
          for q, row in pg_rows(args.pg_reference, spec.name).items()}
    with ExperienceStore(spec.cache, read_only=True) as store:
        store.set_action_config_hash(spec.action_config_hash)
        for protocol in args.protocols:
            for fold in args.folds:
                folder = args.output / protocol / fold
                pending = [
                    variant
                    for variant in args.variants
                    if not (
                        (folder / f"enhanced_{variant}_offline.json").is_file()
                        and (folder / f"enhanced_{variant}.pt").is_file()
                    )
                ]
                if not pending:
                    continue
                split = split_folds(spec.name, protocol)[f"{protocol}_{fold}"]
                train_ids, test_ids = set(split["train"]), set(split["test"])
                if train_ids & test_ids:
                    raise ValueError("train/test overlap")
                folder.mkdir(parents=True, exist_ok=True)
                base_path = (
                    MODEL_ROOT / args.dataset / PROTOCOL_DIRS[protocol] / fold
                    / ("best.pt" if adapt_only else "online-iter-0000.pt")
                )
                base, meta, _ = load_model_checkpoint(
                    base_path, hidden=128, device=device)
                if set(meta["runtime_replay"]["training_query_ids"]) != train_ids:
                    raise ValueError(
                        f"checkpoint training split mismatch: {base_path}")
                collect_args = dict(
                    workload=args.dataset, cutoff_ms=2**63 - 1,
                    reward_scale_ms=sum(pg[q]
                                        for q in train_ids) / len(train_ids),
                    catalog=catalog, action_config_hash=spec.action_config_hash,
                    **(dict(include_adapt_stats=True, phases=("adapt",)) if adapt_only else {}),
                )
                print(
                    f"{protocol}/{fold}: building offline train and test targets", flush=True)
                train = collect_replay_targets(
                    store, query_ids=train_ids, **collect_args)
                test = collect_replay_targets(
                    store, query_ids=test_ids, **collect_args)
                if not all(train[phase] for phase in (("adapt",) if adapt_only else DECIDERS)):
                    raise RuntimeError(
                        "one or more stages have no training targets")
                for variant in pending:
                    stem = f"enhanced_{variant}"
                    report_path = folder / f"{stem}_offline.json"
                    checkpoint = folder / f"{stem}.pt"
                    started = time.perf_counter()
                    torch.manual_seed(42)
                    np.random.seed(42)
                    model = build_variant(base, variant, device)
                    if variant == "adapt_enable_ajoin_stats" and args.residual_source:
                        fitted = args.residual_source / protocol / fold / "enhanced_adapt_ajoin_stats.pt"
                        read_only_enable_checkpoint(fitted, checkpoint, args.dataset)
                        model, _, _ = load_model_checkpoint(checkpoint, hidden=128, device=device)
                        losses = {}
                    elif adapt_only:
                        loss, optimizer = fit_adapt_statistics(
                            model, train["adapt"], device, epochs=args.epochs, lr=args.lr
                        )
                        losses = {"adapt": loss}
                    else:
                        optimizer = torch.optim.Adam(
                            model.parameters(), lr=args.lr, weight_decay=1e-5)
                        losses = {}
                        for phase, targets in train.items():
                            np.random.seed(42)
                            losses[phase] = replay_policy_update(
                                model, optimizer, targets, phase, device,
                                epochs=args.epochs, importance_power=0.5,
                            )
                    for phase, loss in losses.items():
                        print(f"{protocol}/{fold}/{stem}: {phase} "
                              f"targets={len(train[phase])} loss={loss:.4f}", flush=True)
                    if not (variant == "adapt_enable_ajoin_stats" and args.residual_source):
                        save_checkpoint_atomic(checkpoint, {
                            "model_state": model.state_dict(),
                            "optimizer_state": optimizer.state_dict(),
                            "metadata": {
                                "enhanced_variant": variant, "hidden": 128, "workload": args.dataset,
                                "trained_heads": meta.get("trained_heads") if adapt_only else list(DECIDERS),
                                "state_ablation": "none",
                                "training_mode": "offline_replay", "epochs": args.epochs,
                                "learning_rate": args.lr, "action_config_hash": spec.action_config_hash,
                                "training_query_ids": sorted(train_ids),
                                "protocol": protocol, "fold": fold, "base_checkpoint": str(base_path),
                                "experience_db": str(spec.cache), "training_catalog": str(args.catalog),
                            },
                        })
                    training_s = time.perf_counter() - started
                    decision_scores = score_recorded_decisions(
                        model, test, device)
                    controller = HierarchicalPolicyController(
                        model_path=str(checkpoint), catalog_path=str(args.catalog),
                        workload=args.dataset, device=args.device,
                    )
                    if controller.source != f"checkpoint:{checkpoint}":
                        raise RuntimeError(
                            f"model did not load: {controller.source}")
                    records = []
                    for q in sorted(test_ids):
                        sql_hash = content_hash(load_query_sql(spec.name, q))
                        if q in spec.fallback_queries:
                            records.append(dict(
                                query_id=q, pg_ms=pg[q], matched=True, old_runtime_ms=pg[q],
                                cache_id=None, status="fallback",
                            ))
                            continue
                        expected = store.expected_result_hash(sql_hash)
                        candidates = [
                            row for row in store.trajectory_cache_candidates(sql_hash=sql_hash)
                            if row["status"] == "timeout"
                            or row["status"] == "ok" and (not expected or row["result_hash"] == expected)
                        ]
                        if candidates and any(not row["trajectory"] for row in candidates) != all(
                            not row["trajectory"] for row in candidates
                        ):
                            raise RuntimeError(
                                f"{q}: mixed bypass and policy trajectories")
                        row = replay_query(controller, candidates)
                        records.append(dict(
                            query_id=q, pg_ms=pg[q], matched=row is not None,
                            old_runtime_ms=row["charged_wall_ms"] if row else None,
                            cache_id=row["cache_id"] if row else None,
                            status=row["status"] if row else "cache_miss",
                        ))
                    hits = sum(row["matched"] for row in records)
                    report = dict(
                        variant=variant, protocol=protocol, fold=fold, hits=hits,
                        total=len(records), training_s=training_s, losses=losses,
                        decisions=decision_scores, queries=records,
                        cached_ws=(
                            sum(row["pg_ms"] for row in records) /
                            sum(row["old_runtime_ms"] for row in records)
                            if hits == len(records) else None
                        ),
                    )
                    write_json(report_path, report)
                    print(f"{protocol}/{fold}/{stem}: hits={hits}/{len(records)} "
                          f"cached_ws={report['cached_ws']} training_s={training_s:.1f}", flush=True)


def retest(args):
    """Run only enhanced checkpoints, never PostgreSQL or a historical policy."""
    if not local_runtime_enabled():
        raise RuntimeError("run enhanced retest inside the database container")
    spec = DATASETS[args.dataset]
    pg = pg_rows(args.pg_reference, spec.name)
    connection = argparse.Namespace(
        host="127.0.0.1", port=5432, user=args.user, workload=spec.name,
        database=args.database or WORKLOAD_DATABASES[spec.name],
    )
    with ExperienceStore(spec.cache, read_only=True) as reference:
        for protocol in args.protocols:
            for fold in args.folds:
                split = split_folds(spec.name, protocol)[f"{protocol}_{fold}"]
                folder = args.output / protocol / fold
                for variant in args.variants:
                    stem = f"enhanced_{variant}"
                    path = folder / f"{stem}_retest.json"
                    if path.exists():
                        continue
                    checkpoint = folder / f"{stem}.pt"
                    if not checkpoint.is_file() or (
                        variant not in (ENCODER_ONLY_VARIANT, *PREDICATE_VARIANTS, *REPLAY_VARIANTS)
                        and not (folder / f"{stem}_offline.json").is_file()
                    ):
                        raise FileNotFoundError(
                            f"offline run is incomplete: {checkpoint}")
                    run = folder / f"{stem}_runtime"
                    run.mkdir(exist_ok=True)
                    query_ids = list(dict.fromkeys(split["test"]))
                    recovered = recovered_runtime_records(run, query_ids)
                    records = list(recovered.values())
                    server = DockerLearnedPolicyServer(
                        container="local", port=args.server_port, profile=spec.profile,
                        runtime_host_dir=run, runtime_container_dir=str(run),
                        run_label=stem, model_container_path=str(checkpoint),
                        model_method="standardmdp_rl", model_hidden=128, workload=spec.name,
                        catalog_container_path=str(args.catalog), model_device=args.device,
                        neurqo_src=str(REPO / "src"),
                        inference_mode="deterministic", temperature=1.0,
                        exploration_epsilon=0.0, coverage_counts_container_path=None,
                        coverage_mix=0.0, coverage_power=0.5, stochastic_heads=None,
                        sampling_seed=42, policy_version=f"{stem}-{protocol}-{fold}",
                        action_ablation="none",
                    )
                    with server, ExperienceStore(
                        folder / f"{stem}.sqlite"
                    ) as buffer:
                        buffer.set_action_config_hash(spec.action_config_hash)
                        offset = 0
                        for q in query_ids:
                            if q in recovered:
                                continue
                            sql = load_query_sql(spec.name, q)
                            sql_hash = content_hash(sql)
                            expected = reference_hashes(reference, spec.name, q, sql_hash, pg[q])
                            if not expected:
                                raise RuntimeError(
                                    f"{q}: no unique recorded result hash")
                            pg_ms = float(pg[q]["runtime_ms"])
                            timeout_ms = STATEMENT_TIMEOUT_MS
                            trace_path = run / f"{q}.db.jsonl"
                            trace_path.unlink(missing_ok=True)
                            execution = execute_sql_once(
                                connection, sql=sql, profile=spec.profile,
                                timeout_ms=timeout_ms, db_trace_container=str(
                                    trace_path),
                                server_url=server.action_url,
                            )
                            decisions, offset = read_jsonl_since(
                                server.policy_log_host, offset)
                            validate_policy_state_contract(decisions)
                            if any(
                                event.get("phase") == "policy_decision"
                                and event["action"].get("model_source") != f"checkpoint:{checkpoint}"
                                for event in decisions
                            ):
                                raise RuntimeError(
                                    f"{q}: policy fell back from the enhanced checkpoint")
                            events = load_jsonl(
                                trace_path) if trace_path.is_file() else []
                            trajectory = semantic_policy_trajectory(decisions)
                            status = execution["status"]
                            if status == "ok" and execution["result_hash"] not in expected:
                                status = "wrong_result"
                            if status == "ok" and not trajectory and q not in spec.fallback_queries:
                                raise RuntimeError(
                                    f"{q}: query returned without a NeurQO decision")
                            actual_ms = execution["client_wall_ms"]
                            charged_ms = timeout_charged_runtime_ms(
                                pg_ms) if status == "timeout" else actual_ms
                            records.append(dict(
                                query_id=q, pg_ms=pg_ms, status=status, runtime_ms=actual_ms,
                                charged_ms=charged_ms, inference_ms=policy_inference_ms(
                                    events, decisions),
                                result_hash=execution["result_hash"], action_trace=actions_json(
                                    trajectory),
                                error=execution["error"],
                                result_validation=(
                                    "recorded_tied_limit_result" if len(expected) > 1
                                    else "recorded_exact_hash"
                                ) if status == "ok" else status,
                            ))
                            if status not in {"ok", "timeout"}:
                                raise RuntimeError(
                                    f"{protocol}/{fold}/{stem}/{q}: {status}: {execution['error']}")
                            buffer.append_execution(
                                query_id=q, sql_hash=sql_hash, trajectory=trajectory, db_events=events,
                                status=status, first_runtime_ms=actual_ms, charged_runtime_ms=charged_ms,
                                timeout_limit_ms=timeout_ms, result_hash=execution["result_hash"],
                                result_rows=execution["result_rows"],
                            )
                            write_json(run / f"{q}.json", records[-1])
                            print(
                                f"{protocol}/{fold}/{stem}/{q}: {status} {charged_ms:.2f} ms", flush=True)
                    write_json(path, records)


def summarize(args):
    output = []
    dataset = DATASETS[args.dataset].name
    for protocol in args.protocols:
        expected = {
            (fold, str(q))
            for fold, spec in split_folds(dataset, protocol).items()
            if fold.rsplit("_", 1)[-1] in args.folds
            for q in spec["test"]
        }
        for variant in args.variants:
            offline_reports = []
            live_records = {}
            for fold in args.folds:
                stem = args.output / protocol / fold / f"enhanced_{variant}"
                offline_path = stem.with_name(stem.name + "_offline.json")
                live_path = stem.with_name(stem.name + "_retest.json")
                if variant not in (*PREDICATE_VARIANTS, *REPLAY_VARIANTS) and offline_path.is_file():
                    offline_reports.append(
                        json.loads(offline_path.read_text()))
                if live_path.is_file():
                    for record in json.loads(live_path.read_text()):
                        key = (f"{protocol}_{fold}", record["query_id"])
                        if key in live_records or key not in expected:
                            raise ValueError(f"unexpected or duplicate test case: {key}")
                        live_records[key] = record
            row = dict(
                protocol=protocol, variant=variant, expected=len(expected),
                replay_hits=sum(report["hits"] for report in offline_reports),
                replay_queries=sum(report["total"]
                                   for report in offline_reports),
                live_queries=len(live_records),
            )
            if live_records.keys() == expected:
                live_records = list(live_records.values())
                ratios = [record["pg_ms"] / record["charged_ms"]
                          for record in live_records]
                row.update(
                    ws=sum(record["pg_ms"] for record in live_records)
                    / sum(record["charged_ms"] for record in live_records),
                    gs=math.exp(sum(math.log(ratio)
                                for ratio in ratios) / len(ratios)),
                    imp_pct=100 *
                    sum(ratio > 1.0 for ratio in ratios) / len(ratios),
                    timeouts=sum(record["status"] ==
                                 "timeout" for record in live_records),
                    pg_s=sum(record["pg_ms"] for record in live_records) / 1000,
                    charged_s=sum(record["charged_ms"] for record in live_records) / 1000,
                    inference_s=sum(record["inference_ms"] for record in live_records) / 1000,
                )
            output.append(row)
    write_json(args.output / "enhanced_summary.json", output)
    for row in output:
        print(json.dumps(row), flush=True)


def compare_offline(args):
    """Compare on the same intersection of recorded test trajectories."""
    if set(args.variants) & {*PREDICATE_VARIANTS, *REPLAY_VARIANTS}:
        return
    with args.pg_reference.open(newline="") as handle:
        old = {
            (row["protocol"], row["fold"], Path(row["sql_path"]).stem): float(row["runtime_ms"])
            for row in ResultDictReader(handle)
            if row["dataset"] == DATASETS[args.dataset].name and row["method"] == "NeurQO"
        }
    output = []
    for protocol in args.protocols:
        variants = {}
        for variant in args.variants:
            reports = [
                json.loads(path.read_text())
                for fold in args.folds
                if (path := args.output / protocol / fold / f"enhanced_{variant}_offline.json").is_file()
            ]
            if len(reports) != len(args.folds):
                break
            variants[variant] = {
                (protocol, report["fold"], row["query_id"]): row
                for report in reports
                for row in report["queries"]
                if row["matched"]
            }
        if len(variants) != len(args.variants):
            continue
        common = set.intersection(set(old), *(set(rows) for rows in variants.values()))
        if not common:
            continue
        first_variant = variants[args.variants[0]]
        pg_total = sum(first_variant[key]["pg_ms"] for key in common)
        output.append(dict(
            protocol=protocol, common_queries=len(common),
            historical_ws=pg_total / sum(old[key] for key in common),
            cached_ws_by_variant={
                variant: pg_total / sum(rows[key]["old_runtime_ms"] for key in common)
                for variant, rows in variants.items()
            },
        ))
    write_json(args.output / "enhanced_offline_comparison.json", output)


def recovered_runtime_records(run, query_ids):
    """Reuse completed measurements when a retest was interrupted."""
    records = {}
    for query_id in query_ids:
        path = run / f"{query_id}.json"
        if path.is_file():
            row = json.loads(path.read_text())
            if row["query_id"] != query_id or row["status"] not in {"ok", "timeout"}:
                raise ValueError(f"invalid recorded measurement: {path}")
            records[query_id] = row
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--retest", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--dataset", choices=DATASETS, default="job")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pg-reference", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOL_DIRS)
    parser.add_argument("--folds", nargs="+", choices=("a",
                        "b", "c"), default=["a", "b", "c"])
    parser.add_argument("--variants", nargs="+",
                        choices=(*VARIANTS, *ADAPT_ONLY_VARIANTS, ENCODER_ONLY_VARIANT,
                                 *PREDICATE_VARIANTS, *REPLAY_VARIANTS),
                        default=list(VARIANTS))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--database")
    parser.add_argument("--user", default="neurdb")
    parser.add_argument("--server-port", type=int, default=18953)
    parser.add_argument("--residual-source", type=Path)
    args = parser.parse_args()
    protocols = DATASETS[args.dataset].protocols
    args.protocols = args.protocols or protocols
    if set(args.protocols) - set(protocols):
        parser.error(f"{args.dataset} supports only {protocols}")
    if set(args.variants) & set(ADAPT_ONLY_VARIANTS) and set(args.variants) & set(VARIANTS):
        parser.error("run Adapt-only variants separately from the first-round variants")
    args.output = args.output.resolve()
    if not args.output.name.startswith("enhanced_"):
        parser.error("--output must be an enhanced_* directory")
    if args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs and learning rate must be positive")
    if set(args.variants) & {ENCODER_ONLY_VARIANT, *PREDICATE_VARIANTS, *REPLAY_VARIANTS} and not (args.retest or args.summarize):
        parser.error("prepare batched and predicate checkpoints with their dedicated runners")
    if args.summarize:
        summarize(args)
        compare_offline(args)
    elif args.catalog is None or not args.catalog.is_file():
        parser.error("--catalog must point to a database catalog snapshot")
    elif args.retest:
        retest(args)
    else:
        offline(args)


if __name__ == "__main__":
    main()
