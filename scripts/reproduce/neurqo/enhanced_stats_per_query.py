#!/usr/bin/env python3
"""STATS-CEB panel of the per-query performance figure (TKDE extension).

Same definitions as the JOB/STACK panels:
* ``Δt(q) = t_PG(q) - t_NeurQO(q)`` in seconds (positive = NeurQO faster). t_PG is the 2026-12-10
  NeurQO-pipeline PostgreSQL baseline used by the STATS main-table cells; t_NeurQO is the
  charged first-run time of the original-encoder policy (main-table row ``NeurQO``) in the
  formal-best test episodes, union of the three folds per protocol.
* Query IDs are aligned across the available protocols (base-query, leave-one-out, random;
  leave-one-out covers 96 of the 141 queries); the panel reports the mean and min--max of Δt.
* ``# Joins`` counts join operators (Hash Join, Merge Join, Nested Loop) in the PostgreSQL plan,
  and ``Intermediate Rows`` sums their ``Actual Rows``, from EXPLAIN ANALYZE with NeurQO off
  (scripts/reproduce/neurqo/enhanced_explain_corpus.py).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXPLORE = ROOT / "results" / "benchmark" / "tkde"
TRAIN = EXPLORE / "train"
PG = TRAIN / "enhanced_stats_base_ra" / "reports" / "stats" / "postgres" / "baseline.json"
DEFAULT_EXPLAIN = EXPLORE / "stats_ceb" / "enhanced_pg_explain_full"
# The three ~45 s queries exceed the 60 s statement timeout under EXPLAIN ANALYZE instrumentation;
# they were re-explained with a 300 s timeout into this directory.
RETRY_EXPLAIN = EXPLORE / "stats_ceb" / "enhanced_pg_explain_full_t300"
DEFAULT_OUT = EXPLORE / "stats_ceb" / "enhanced_stats_per_query.csv"
PROTOCOLS = (("bq", "base_query"), ("loo", "leave_one_out"), ("r", "random"))
JOINS = {"Hash Join", "Merge Join", "Nested Loop"}


def join_stats(node: dict) -> tuple[int, float]:
    count, rows = (1, float(node.get("Actual Rows") or 0)) if node["Node Type"] in JOINS else (0, 0.0)
    for child in node.get("Plans", []):
        c, r = join_stats(child)
        count, rows = count + c, rows + r
    return count, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--explain-dir", type=Path, default=DEFAULT_EXPLAIN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    pg = {q: v["official_charged_ms"] / 1000.0 for q, v in json.loads(PG.read_text()).items()}
    nqo: dict[str, dict[str, float]] = {}
    for short, protocol in PROTOCOLS:
        for fold in "abc":
            run = f"enhanced_stats_base_{short}{fold}p200i16"
            (episodes,) = glob.glob(str(TRAIN / run / "reports" / "stats" / "*formal-best*test*" / "episodes.csv"))
            for row in csv.DictReader(open(episodes)):
                if row["is_warmup"] == "True":
                    continue
                if protocol in nqo.setdefault(row["query_id"], {}):
                    raise RuntimeError(f"{row['query_id']} appears twice in {protocol}")
                nqo[row["query_id"]][protocol] = float(row["charged_wall_ms"]) / 1000.0
    if set(nqo) != set(pg):
        raise RuntimeError("NeurQO test coverage differs from the 141 PG-baseline queries")

    rows = []
    for qid in sorted(pg):
        plans = json.loads((args.explain_dir / f"{qid}.json").read_text())
        if plans[0]["status"] == "timeout" and (RETRY_EXPLAIN / f"{qid}.json").exists():
            plans = json.loads((RETRY_EXPLAIN / f"{qid}.json").read_text())
        if len(plans) != 1 or plans[0]["status"] != "ok":
            raise RuntimeError(f"{qid}: missing EXPLAIN ANALYZE plan")
        joins, inter = join_stats(plans[0]["plan"]["Plan"])
        deltas = {p: pg[qid] - t for p, t in nqo[qid].items()}
        rows.append({
            "query": qid,
            "pg_s": f"{pg[qid]:.6f}",
            **{f"neurqo_{p}_s": (f"{nqo[qid][p]:.6f}" if p in nqo[qid] else "") for _, p in PROTOCOLS},
            "protocols": len(deltas),
            "mean_delta_s": f"{sum(deltas.values()) / len(deltas):.6f}",
            "min_delta_s": f"{min(deltas.values()):.6f}",
            "max_delta_s": f"{max(deltas.values()):.6f}",
            "joins": joins,
            "intermediate_rows": f"{inter:.0f}",
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    deltas = [float(r["mean_delta_s"]) for r in rows]
    print(f"{len(rows)} queries; faster on {sum(d > 0 for d in deltas)}, slower on {sum(d < 0 for d in deltas)}; "
          f"mean Δt range {min(deltas):.2f}..{max(deltas):.2f} s; saved to {args.out}")


if __name__ == "__main__":
    main()
