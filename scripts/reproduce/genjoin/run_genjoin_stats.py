#!/usr/bin/env python3
"""Reproduce GenJoin on STATS-CEB (TKDE main-table columns).

Reuses the TPC-H adapter (released CVAE, query/plan encoding, random hint
generation, runtime-gap pairing, fold-isolated training) with only the STATS
settings:

* the STATS query ids, database and schema graph (derived from the 141
  statements, as for TPC-H);
* all nine STATS folds (base_query / leave_one_out / random, a-c) trained and
  evaluated in one pass;
* a reduced collection budget (user decision 2026-12-13: GenJoin + HybridQO
  must finish within 5 hours on STATS): ``--candidates`` defaults to 8 instead
  of 200, and candidate collection times out at min(360 s, 2 * PostgreSQL)
  instead of 5 *. Test execution keeps min(360 s, 5 * PostgreSQL).

Each fold's model is trained only on pairs from its training queries.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import psycopg2

import scripts.reproduce.genjoin.run_genjoin_tpch as base
from benchmarking.workloads import (
    DEFAULT_BASELINE_WORK_ROOT,
    SPLIT_PROTOCOLS,
    connect as _connect,
    dynamic_timeout_s as _dynamic_timeout_s,
    load_postgres_times,
    set_timeout as _set_timeout,
    split_folds,
    workload_query_ids,
)

WORKLOAD = "STATS"
DEFAULT_CANDIDATES = 8
COLLECTION_TIMEOUT_FACTOR = 2.0
DB_USER = "neurdb"


def all_split_folds(workload: str, _protocol: str) -> dict:
    folds = {}
    for protocol in SPLIT_PROTOCOLS[workload]:
        folds.update(split_folds(workload, protocol))
    return folds


base.WORKLOAD = WORKLOAD
base.PROTOCOL = "base_query+leave_one_out+random"
base.split_folds = all_split_folds
base.connect = lambda workload, **kw: _connect(workload, **{"user": DB_USER, **kw})


def _set_timeout_retrying(cursor, timeout_s):
    # Same late-cancellation race that workloads.reset_session already retries: with STATS'
    # millisecond queries (2 x PG timeouts of ~60 ms) a statement_timeout cancel can land on the
    # following SET. The cancel is consumed once, so one retry suffices.
    for attempt in range(2):
        try:
            return _set_timeout(cursor, timeout_s)
        except psycopg2.errors.QueryCanceled:
            if attempt:
                raise


base.set_timeout = _set_timeout_retrying


def prepare() -> dict:
    """``base.prepare`` with the STATS query ids instead of TPC-H Q1-Q22."""
    base.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    query_specs: Dict[str, dict] = {}
    all_edges: set[Tuple[Tuple[str, str], Tuple[str, str]]] = set()
    for query_id in workload_query_ids(WORKLOAD):
        sql = base.clean_sql(query_id)
        blocks = base.parse_query_blocks(sql)
        joins = []
        for block in blocks:
            for join in block["joins"]:
                edge = base.canonical_edge(join)
                all_edges.add(edge)
                if (join["left_table"], join["left_column"]) == edge[0]:
                    left_alias, right_alias = join["left_alias"], join["right_alias"]
                else:
                    left_alias, right_alias = join["right_alias"], join["left_alias"]
                joins.append({**join, "block_id": block["block_id"],
                              "edge": [list(edge[0]), list(edge[1])],
                              "encoding_left_alias": left_alias,
                              "encoding_right_alias": right_alias})
        query_specs[query_id] = {"query_id": query_id, "sql_sha256": base.sql_hash(sql),
                                 "blocks": blocks, "joins": joins}
    ordered_edges = sorted(all_edges)
    edge_to_idx = {edge: idx for idx, edge in enumerate(ordered_edges)}
    for spec in query_specs.values():
        for join in spec["joins"]:
            join["edge_idx"] = edge_to_idx[(tuple(join["edge"][0]), tuple(join["edge"][1]))]
        spec["valid_edges"] = sorted({join["edge_idx"] for join in spec["joins"]})
        spec["supported"] = bool(spec["valid_edges"])
    with base.database_lock():
        connection = base.connect(WORKLOAD)
        cursor = connection.cursor()
        try:
            base.reset_session(cursor, load_pg_hint_plan=True)
            cardinalities = base.full_cardinalities(cursor)
            for query_id, spec in query_specs.items():
                scans = base.scan_rows(base.explain_plan(cursor, base.clean_sql(query_id)))
                selectivities = base.alias_selectivities(spec, scans, cardinalities)
                spec["prepared_selectivities"] = selectivities
                spec["query_encoding"] = base.query_encoding(
                    spec, len(ordered_edges), selectivities).tolist()
        finally:
            cursor.close()
            connection.close()
    metadata = {
        "method": "GenJoin", "workload": WORKLOAD, "protocol": base.PROTOCOL,
        "adapter": "single-run STATS reproduction (TPC-H adapter, reduced budget)",
        "created_at_utc": base.utc_now(),
        "source_commit": "7c6236f5eb163b0c2caf07d7c91e07cbcc87ff98",
        "candidate_runs_per_hint_set": 1, "num_edges": len(ordered_edges),
        "edges": [{"edge_idx": i, "left_table": e[0][0], "left_column": e[0][1],
                   "right_table": e[1][0], "right_column": e[1][1]}
                  for i, e in enumerate(ordered_edges)],
        "queries": query_specs,
        "supported_queries": [q for q, s in query_specs.items() if s["supported"]],
        "fallback_queries": [q for q, s in query_specs.items() if not s["supported"]],
    }
    base.atomic_json(base.OUTPUT_DIR / "workload.json", metadata)
    print(json.dumps({"num_edges": metadata["num_edges"],
                      "supported": len(metadata["supported_queries"]),
                      "fallback_queries": metadata["fallback_queries"]}, indent=2), flush=True)
    return metadata


def collect(candidates: int, factor: float) -> None:
    base.dynamic_timeout_s = lambda pg_time_s, _factor=5.0: _dynamic_timeout_s(pg_time_s, factor)
    try:
        base.collect(candidates)
    finally:
        base.dynamic_timeout_s = _dynamic_timeout_s


def summarize(postgres_csv: Path) -> dict:
    pg_times = load_postgres_times(postgres_csv, time_column="run1_charged_s")
    with (base.OUTPUT_DIR / "random_results.csv").open(newline="") as handle:
        rows = {(r["fold"], r["query_id"]): r for r in csv.DictReader(handle)}
    summary = {}
    for protocol in SPLIT_PROTOCOLS[WORKLOAD]:
        expected = [(f, q) for f, s in split_folds(WORKLOAD, protocol).items() for q in s["test"]]
        if not set(expected) <= set(rows):
            raise RuntimeError(f"GenJoin {protocol} result coverage is incomplete")
        cells = {}
        for label, with_inference in (("with_inference", True), ("without_inference", False)):
            pairs = [(pg_times[q], max(1e-6, float(rows[(f, q)]["method_runtime_s"])
                                       - (0.0 if with_inference else float(rows[(f, q)]["mean_inference_s"]))))
                     for f, q in expected]
            cells[label] = {"WS": sum(p for p, _ in pairs) / sum(m for _, m in pairs),
                            "GS": math.exp(sum(math.log(p / m) for p, m in pairs) / len(pairs)),
                            "Imp": sum(m < p for p, m in pairs), "n": len(pairs)}
        cells["fallback"] = sum(rows[k]["used_fallback"].lower() == "true" for k in expected)
        summary[protocol] = cells
    base.atomic_json(base.OUTPUT_DIR / "stats_summary.json", summary)
    return summary


def main() -> None:
    global DB_USER
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "validate", "collect", "train", "evaluate",
                                          "summarize", "all"))
    parser.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES)
    parser.add_argument("--collection-timeout-factor", type=float, default=COLLECTION_TIMEOUT_FACTOR)
    parser.add_argument("--pair-gap", type=float, default=base.DEFAULT_PAIR_GAP)
    parser.add_argument("--models", type=int, default=base.DEFAULT_MODELS)
    parser.add_argument("--epochs", type=int, default=base.DEFAULT_EPOCHS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_BASELINE_WORK_ROOT)
    parser.add_argument("--user", default=DB_USER)
    args = parser.parse_args()
    DB_USER = args.user
    root = args.output_root.resolve() / WORKLOAD.lower()
    base.OUTPUT_DIR = root / "genjoin"
    base.POSTGRES_CSV = root / "postgres.csv"
    if args.stage in {"prepare", "all"}:
        prepare()
    if args.stage in {"validate", "all"}:
        base.validate()
    if args.stage in {"collect", "all"}:
        collect(args.candidates, args.collection_timeout_factor)
    if args.stage in {"train", "all"}:
        base.train(candidates=args.candidates, pair_gap=args.pair_gap,
                   n_models=args.models, epochs=args.epochs)
    if args.stage in {"evaluate", "all"}:
        try:
            base.evaluate(args.models)
        except RuntimeError as exc:   # the TPC-H summary dedups by query id; ours is per protocol
            print(f"base summary skipped: {exc}", flush=True)
    if args.stage in {"summarize", "evaluate", "all"}:
        print(json.dumps(summarize(base.POSTGRES_CSV), indent=2), flush=True)


if __name__ == "__main__":
    main()
