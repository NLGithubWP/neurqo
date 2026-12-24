#!/usr/bin/env python3
"""Adapt and evaluate HybridQO on STATS-CEB (TKDE main-table columns).

Reuses the TPC-H adapter (SPINN value model, MCTS hint search, online training,
fold-isolated training, inference-only test execution, explicit PostgreSQL
fallback) with only the STATS-specific settings:

* the STATS database (``enhanced_stats``) and its eight aliases;
* all nine STATS folds (base_query / leave_one_out / random, a-c), one process
  per fold as for TPC-H;
* a reduced training budget: ``--epochs`` defaults to 2 instead of 50 (user
  decision 2026-12-13: GenJoin + HybridQO must finish within 5 hours on STATS;
  50 epochs x ~100 training queries x 9 folds would take about two days).

Test timeouts stay min(360 s, 5 * PostgreSQL); training sees only the fold's
training queries.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import scripts.reproduce.hybridqo.run_hybridqo_tpch as base
from benchmarking.workloads import (
    DEFAULT_BASELINE_WORK_ROOT,
    SPLIT_PROTOCOLS,
    load_postgres_times,
    split_folds,
)

WORKLOAD = "STATS"
STATS_ALIASES = ("start", "b", "c", "p", "ph", "pl", "t", "u", "v")
ALL_FOLDS = [f"{protocol}_{suffix}" for protocol in SPLIT_PROTOCOLS[WORKLOAD] for suffix in "abc"]

base.WORKLOAD = WORKLOAD
base.ALIASES = STATS_ALIASES
_install_tpch_config = base.install_tpch_config


def install_stats_config(args: argparse.Namespace, output_dir: Path) -> None:
    _install_tpch_config(args, output_dir)   # reads base.WORKLOAD / base.ALIASES
    import ImportantConfig

    parent = ImportantConfig.Config

    class STATSConfig(parent):
        def __init__(self) -> None:
            super().__init__()
            self.database = "enhanced_stats"
            self.log_file = str(output_dir / "hybridqo_stats.log")

    ImportantConfig.Config = STATSConfig


def all_split_folds(workload: str, _protocol: str) -> dict:
    """The TPC-H runner looks folds up under "random"; STATS folds span three protocols."""
    folds = {}
    for protocol in SPLIT_PROTOCOLS[workload]:
        folds.update(split_folds(workload, protocol))
    return folds


base.install_tpch_config = install_stats_config
base.split_folds = all_split_folds


def summarize(output_dir: Path, postgres_path: Path) -> dict:
    pg_times = load_postgres_times(postgres_path, time_column="run1_charged_s")
    summary = {}
    for protocol in SPLIT_PROTOCOLS[WORKLOAD]:
        rows, expected = {}, []
        for fold, spec in split_folds(WORKLOAD, protocol).items():
            path = output_dir / f"{fold}_results.csv"
            if not path.is_file():
                raise RuntimeError(f"missing {path}")
            with path.open(newline="") as handle:
                rows.update({(fold, r["query_id"]): r for r in csv.DictReader(handle)})
            expected += [(fold, q) for q in spec["test"]]
        if not set(expected) <= set(rows):
            raise RuntimeError(f"HybridQO {protocol} result coverage is incomplete")
        cells = {}
        for label, with_inference in (("with_inference", True), ("without_inference", False)):
            pairs = [(pg_times[q], max(1e-6, float(rows[(f, q)]["method_runtime_s"])
                                       + (float(rows[(f, q)]["inference_s"]) if with_inference else 0.0)))
                     for f, q in expected]
            cells[label] = {
                "WS": sum(p for p, _ in pairs) / sum(m for _, m in pairs),
                "GS": math.exp(sum(math.log(p / m) for p, m in pairs) / len(pairs)),
                "Imp": sum(m < p for p, m in pairs), "n": len(pairs),
            }
        cells["fallback"] = sum(rows[k]["chosen_plan"] in ("PG", "PG_fallback") for k in expected)
        summary[protocol] = cells
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("run", "summarize"), default="run")
    parser.add_argument("--fold", choices=ALL_FOLDS, default="random_a")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-train-queries", type=int, default=0)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_BASELINE_WORK_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--postgres-csv", type=Path)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=15432)
    parser.add_argument("--user", default="pgdb")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prediction-only", action="store_true")
    args = parser.parse_args()
    root = args.output_root.resolve() / WORKLOAD.lower()
    output_dir = args.output_dir.resolve() if args.output_dir else root / "hybridqo"
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.postgres_csv is None:
        args.postgres_csv = root / "postgres.csv"
    if args.phase == "summarize":
        print(json.dumps(summarize(output_dir, args.postgres_csv.resolve()), indent=2))
        return
    print(json.dumps(base.run_fold(args, output_dir), indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
