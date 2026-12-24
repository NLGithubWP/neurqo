#!/usr/bin/env python3
"""STATS-CEB cells of the resource-overhead table (TKDE extension).

Same definitions as results/benchmark/nqo/analyze_nqo_overhead.py (JOB/STACK/TPC-H):
* (a) materialization footprint: number of ``split`` db events per query and the sum of their
  ``materialized.bytes``.  QuerySplit = the always-decompose action profile on all 141 queries;
  its episodes.csv stores ``rounds`` (= all db events: query_start + splits + final +
  query_complete) and the split-event bytes, so materializations = rounds - 3 (asserted against
  the NeurQO traces below, where both quantities are available).
* (b) NeurQO-specific online overhead as % of end-to-end (charged) time: inference
  (``timing_ms.policy``), Dec setup (``analyze`` + ``residual_rewrite``), Enum (``search``),
  Filter build (``lip_build``), AJoin build (``aja_build``).
NeurQO = the original-encoder policy (main-table row ``NeurQO``), random split, union of the
three folds' formal-best test episodes; db events are read read-only from each run's experience
database (formal episodes are cache replays).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sqlite3
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRAIN = ROOT / "results" / "benchmark" / "tkde" / "train"
ACTIONS = TRAIN / "enhanced_stats_base_ra" / "reports" / "stats" / "actions" / "episodes.csv"
DEFAULT_EXPERIENCE = ROOT / "results" / "buffers" / "tkde"
MIB = 1024.0 * 1024.0


def events(payload: bytes, encoding: str) -> list[dict]:
    return json.loads(zlib.decompress(payload) if encoding == "zlib" else payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experience-root", type=Path, default=DEFAULT_EXPERIENCE)
    args = parser.parse_args()

    qs = [r for r in csv.DictReader(open(ACTIONS))
          if r["profile"] == "query_split" and r["is_warmup"] != "True"]
    if len(qs) != 141 or len({r["query_id"] for r in qs}) != 141 or any(r["status"] != "ok" for r in qs):
        raise RuntimeError("unexpected QuerySplit coverage on STATS-CEB")
    qs_mat = {r["query_id"]: (int(r["rounds"]) - 3, int(r["materialized_bytes"])) for r in qs}

    totals: defaultdict[str, float] = defaultdict(float)
    nqo_mat: dict[str, tuple[int, int]] = {}
    for fold in "abc":
        run = f"enhanced_stats_base_r{fold}p200i16"
        (episodes,) = glob.glob(str(TRAIN / run / "reports" / "stats" / "*formal-best*test*" / "episodes.csv"))
        db = sqlite3.connect(f"file:{args.experience_root / (run + '.sqlite')}?mode=ro", uri=True)
        for row in csv.DictReader(open(episodes)):
            if row["is_warmup"] == "True":
                continue
            hit = db.execute("SELECT db_events_payload, db_events_encoding FROM replay_cache WHERE cache_id = ?",
                             (row["cache_source"],)).fetchone()
            if hit is None:
                raise RuntimeError(f"{run} {row['query_id']}: cache entry missing")
            evs = events(hit[0], hit[1])
            if int(row["rounds"]) != len(evs) or sum(e.get("phase") != "split" for e in evs) != 3:
                raise RuntimeError(f"{run} {row['query_id']}: unexpected event layout")
            splits = [e for e in evs if e.get("phase") == "split"]
            nqo_mat[row["query_id"]] = (len(splits), sum(int((e.get("materialized") or {}).get("bytes") or 0) for e in splits))
            totals["end_to_end"] += float(row["charged_wall_ms"])
            for e in evs:
                t = e.get("timing_ms") or {}
                for k in ("policy", "analyze", "residual_rewrite", "search", "lip_build", "aja_build"):
                    totals[k] += float(t.get(k) or 0.0)
    if set(nqo_mat) != set(qs_mat):
        raise RuntimeError("NeurQO random-split test union does not cover the 141 queries")

    n = len(qs_mat)
    qs_count, qs_bytes = sum(v[0] for v in qs_mat.values()), sum(v[1] for v in qs_mat.values())
    nq_count, nq_bytes = sum(v[0] for v in nqo_mat.values()), sum(v[1] for v in nqo_mat.values())
    same = sum(nqo_mat[q] == qs_mat[q] for q in qs_mat)
    print("(a) Materialization footprint, STATS-CEB (random split)")
    print(f"  QuerySplit  mat/query={qs_count / n:.2f}  MiB/query={qs_bytes / n / MIB:.2f}")
    print(f"  NeurQO      mat/query={nq_count / n:.2f}  MiB/query={nq_bytes / n / MIB:.2f}  "
          f"reduction={100.0 * (qs_bytes - nq_bytes) / qs_bytes:.1f}%")
    print(f"  queries with identical (count, bytes): {same}/{n}")

    e2e = totals["end_to_end"]
    cells = {
        "Inf.": totals["policy"],
        "Dec. setup": totals["analyze"] + totals["residual_rewrite"],
        "Enum": totals["search"],
        "Filter build": totals["lip_build"],
        "AJoin build": totals["aja_build"],
    }
    print("(b) NeurQO-specific online overhead, STATS-CEB (% of end-to-end time)")
    for name, value in cells.items():
        print(f"  {name:12s} {100.0 * value / e2e:.2f}")
    print(f"  {'Total':12s} {100.0 * sum(cells.values()) / e2e:.2f}")


if __name__ == "__main__":
    main()
