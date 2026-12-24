#!/usr/bin/env python3
"""Collect, train, and evaluate AutoSteer on STATS-CEB (TKDE main-table columns).

Reuses the TPC-H adapter unchanged (query-span exploration, depth-3 DP hint
search, Bao/TCNN predictor, one sequential measurement per candidate, timeouts
min(360 s, 5 * PostgreSQL), fold-isolated training, one execution per selected
test configuration). The only differences: the workload is STATS, and every
STATS protocol (base_query, leave_one_out, random) is evaluated instead of
random only. The candidate collection is workload-wide and shared by all folds;
each fold's model sees only its training queries.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Dict

import numpy as np

import scripts.reproduce.autosteer.run_autosteer_tpch as base
from benchmarking.workloads import (
    DEFAULT_BASELINE_WORK_ROOT,
    SPLIT_PROTOCOLS,
    CsvResultStore,
    connect,
    dynamic_timeout_s,
    execute_once,
    load_postgres_times,
    one_result_to_row,
    query_path,
    query_sql,
    split_folds,
    sql_sha256,
    workload_query_ids,
)

WORKLOAD = "STATS"
base.WORKLOAD = WORKLOAD   # the shared collection code reads the module-level workload


def execute_protocol(args, output_dir: Path, pg_times, protocol, predictions_by_fold,
                     inference_by_fold) -> None:
    store = CsvResultStore(output_dir / f"{protocol}_results.csv", base.RESULT_FIELDS)
    connection = connect(WORKLOAD, host=args.host, port=args.port, user=args.user)
    cursor = connection.cursor()
    knobs = base.load_knobs()
    try:
        total = sum(len(values) for values in predictions_by_fold.values())
        index = 0
        for fold, predictions in predictions_by_fold.items():
            for query_id, config in predictions.items():
                index += 1
                sql = query_sql(WORKLOAD, query_id)
                digest = sql_sha256(sql)
                timeout_s = dynamic_timeout_s(pg_times[query_id])
                result_key = f"{WORKLOAD}:autosteer-test:{protocol}:{fold}:{query_id}"
                previous = store.get(result_key)
                if (previous and previous["sql_sha256"] == digest
                        and previous["disabled_rules"] == base.config_text(config)
                        and abs(float(previous["timeout_s"]) - timeout_s) < 1e-9):
                    print(f"[{WORKLOAD} AutoSteer {protocol} {index}/{total}] {fold} {query_id} "
                          f"resume {previous['measured_s']}s", flush=True)
                    continue
                base.set_optimizer_config(cursor, knobs, config)
                result = execute_once(cursor, sql, timeout_s=timeout_s)
                row = {
                    "result_key": result_key, "workload": WORKLOAD, "protocol": protocol,
                    "fold": fold, "query_id": query_id,
                    "sql_path": str(query_path(WORKLOAD, query_id).relative_to(base.ROOT)),
                    "sql_sha256": digest, "disabled_rules": base.config_text(config),
                    "inference_s": inference_by_fold[fold][query_id],
                    "pg_measured_s": pg_times[query_id],
                }
                row.update(one_result_to_row(result))
                store.append(row)
                print(f"[{WORKLOAD} AutoSteer {protocol} {index}/{total}] {fold} {query_id} "
                      f"config={base.config_text(config)} {result.charged_runtime_s:.6f}s"
                      f"{' timeout/error' if result.error else ''}", flush=True)
    finally:
        cursor.close()
        connection.close()


def summarize_protocol(output_dir: Path, pg_times, protocol) -> dict:
    with (output_dir / f"{protocol}_results.csv").open(newline="") as handle:
        rows = {(r["fold"], r["query_id"]): r for r in csv.DictReader(handle)}
    expected = [(fold, q) for fold, spec in split_folds(WORKLOAD, protocol).items()
                for q in spec["test"]]
    if set(rows) != set(expected):
        raise RuntimeError(f"AutoSteer {WORKLOAD} {protocol} result coverage is incomplete")
    pairs = [(pg_times[q], float(rows[(fold, q)]["run1_charged_s"])) for fold, q in expected]
    summary = {
        "method": "AutoSteer", "workload": WORKLOAD, "protocol": protocol,
        "test_records": len(pairs),
        "WS": sum(p for p, _ in pairs) / sum(m for _, m in pairs),
        "GS": math.exp(sum(math.log(p / m) for p, m in pairs) / len(pairs)),
        "Imp": sum(m < p for p, m in pairs),
        "timeouts_or_errors": sum(bool(rows[k]["run1_error"]) for k in expected),
    }
    return summary


def train_and_test(args, output_dir: Path, pg_times: Dict[str, float]) -> dict:
    records = base.load_collection(output_dir / "collection.csv")
    missing = [q for q in workload_query_ids(WORKLOAD) if not records.get(q)]
    if missing:
        raise RuntimeError(f"AutoSteer collection missing {missing}")
    summaries = {}
    for protocol in SPLIT_PROTOCOLS[WORKLOAD]:
        predictions_by_fold, inference_by_fold, audit_by_fold = {}, {}, {}
        for index, (fold, spec) in enumerate(split_folds(WORKLOAD, protocol).items()):
            model, audit = base.train_fold(fold, spec, records, output_dir / "models",
                                           args.seed + index)
            predictions, inference_times = base.choose_test_configs(model, spec, records)
            predictions_by_fold[fold] = predictions
            inference_by_fold[fold] = inference_times
            audit_by_fold[fold] = audit
            print(f"[{WORKLOAD} AutoSteer train] {fold} candidates={audit['training_candidates']} "
                  f"time={audit['training_s']:.3f}s", flush=True)
        (output_dir / f"{protocol}_predictions.json").write_text(json.dumps({
            "predictions": {fold: {q: base.config_text(c) for q, c in values.items()}
                            for fold, values in predictions_by_fold.items()},
            "inference_s": inference_by_fold, "fold_audit": audit_by_fold,
        }, indent=2, sort_keys=True) + "\n")
        execute_protocol(args, output_dir, pg_times, protocol, predictions_by_fold,
                         inference_by_fold)
        summaries[protocol] = summarize_protocol(output_dir, pg_times, protocol)
    (output_dir / "summary.json").write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("collect", "train-test", "all"), default="all")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_BASELINE_WORK_ROOT)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=15432)
    parser.add_argument("--user", default="pgdb")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    output_dir = args.output_root.resolve() / WORKLOAD.lower() / "autosteer"
    output_dir.mkdir(parents=True, exist_ok=True)
    pg_times = load_postgres_times(args.output_root.resolve() / WORKLOAD.lower() / "postgres.csv",
                                   time_column="run1_charged_s")
    if args.phase in ("collect", "all"):
        base.collect_all(args, output_dir, pg_times)
    if args.phase in ("train-test", "all"):
        print(json.dumps(train_and_test(args, output_dir, pg_times), indent=2, sort_keys=True),
              flush=True)


if __name__ == "__main__":
    main()
