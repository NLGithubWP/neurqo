#!/usr/bin/env python3
"""Summarize the STATS <-> JOB / STACK / TPC-H zero-shot transfer runs (TKDE Figure 6).

WS = sum(PG) / sum(NeurQO) over the union of the three random-split test folds, first run, NeurQO
time = the pipeline's charged_wall_ms (includes policy inference and failure charges).
PG reference: the paper's first-run PostgreSQL (results/benchmark/nqo/nqo_runs.csv) for JOB / STACK /
TPC-H targets, as in the existing Figure 6 directions; the STATS main-table PG reference
(enhanced_stats_base_ra) for the STATS target.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from optimization.naming import ResultDictReader  # noqa: E402

EXPLORE = ROOT / "results" / "benchmark" / "tkde"
OUT = EXPLORE / "transfer"
STATS_PG = EXPLORE / "train" / "enhanced_stats_base_ra" / "reports" / "stats" / "postgres" / "baseline.json"
NAMES = {"job": "JOB", "stack": "STACK", "tpch": "TPCH", "stats": "STATS", "mixed": "MIXED"}
DIRECTIONS = [("tpch", "stats"), ("job", "stats"), ("stack", "stats"),
              ("stats", "tpch"), ("stats", "job"), ("stats", "stack"), ("mixed", "stats")]


def pg_reference() -> dict[str, dict[str, float]]:
    runs = list(ResultDictReader(open(ROOT / "results" / "benchmark" / "nqo" / "nqo_runs.csv")))
    pg: dict[str, dict[str, float]] = {}
    for r in runs:
        if r["method"] == "PostgreSQL":
            pg.setdefault(r["dataset"], {})[os.path.basename(r["sql_path"])[:-4]] = float(r["runtime_ms"])
    pg["STATS"] = {q: v["official_charged_ms"] for q, v in json.loads(STATS_PG.read_text()).items()}
    return pg


def main() -> None:
    pg = pg_reference()
    rows = []
    for source, target in DIRECTIONS:
        if source == "mixed":
            # Mixed (JOB + STACK + TPC-H) policy of each fold, further trained for two replay epochs on
            # STATS-CEB's training queries of that fold, then tested on the fold (no checkpoint choice).
            episodes = sorted(p for f in "abc" for p in glob.glob(str(
                OUT / f"enhanced_mixedft_stats_r{f}e2" / "reports" / "stats" / f"random-{f}-formal-best-*-test-statewise"
                / "episodes.csv")))
        else:
            run = OUT / f"enhanced_transfer_{source}2{target}"
            episodes = sorted(glob.glob(str(run / "reports" / target / "test-*-random-*" / "episodes.csv")))
        if len(episodes) != 3:
            print(f"{source}->{target}: {len(episodes)}/3 folds, skipped")
            continue
        ref = pg[NAMES[target]]
        pairs, status = [], {}
        for path in episodes:
            for r in csv.DictReader(open(path)):
                if r["is_warmup"] == "True":
                    continue
                pairs.append((ref[r["query_id"]], float(r["charged_wall_ms"])))
                status[r["status"]] = status.get(r["status"], 0) + 1
        if len(pairs) != len(ref):
            raise RuntimeError(f"{source}->{target}: {len(pairs)} results for {len(ref)} queries")
        ws = sum(p for p, _ in pairs) / sum(n for _, n in pairs)
        gs = math.exp(sum(math.log(p / n) for p, n in pairs) / len(pairs))
        imp = sum(n < p for p, n in pairs)
        rows.append({"source": NAMES[source], "target": NAMES[target], "queries": len(pairs),
                     "ws": f"{ws:.6f}", "gs": f"{gs:.6f}", "imp": f"{imp}/{len(pairs)} ({100 * imp / len(pairs):.2f}%)",
                     "pg_total_s": f"{sum(p for p, _ in pairs) / 1000:.1f}",
                     "neurqo_total_s": f"{sum(n for _, n in pairs) / 1000:.1f}",
                     "status": json.dumps(status, sort_keys=True)})
        print(f"{NAMES[source]:5s} -> {NAMES[target]:5s}: WS {ws:.3f}  GS {gs:.3f}  Imp {imp}/{len(pairs)}  {status}")
    with (OUT / "enhanced_transfer_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["source"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUT / 'enhanced_transfer_summary.csv'}")


if __name__ == "__main__":
    main()
