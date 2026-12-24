#!/usr/bin/env python3
"""STATS-CEB main-table cells for the three NeurQO rows (TKDE extension).

Rows: NeurQO (original encoder), + Batched, + Batched + CS; each with and without inference time.
Runtime = formal-best test episode `charged_wall_ms` (first run, fold union per protocol), PG =
the 2026-12-10 NeurQO-pipeline baseline (same reference as the non-learned STATS cells).

Inference time follows `scripts/reproduce/neurqo/run.py::policy_inference_ms` used for JOB/STACK/
TPC-H: the sum of the kernel-measured `timing_ms.policy` over the query's db events. The formal
episodes are execution-cache replays (`cache_source`), so the db events are read from the run's
experience database (`replay_cache`, opened read-only). As in the main-table builder, inference is
subtracted only for status "ok".
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import sqlite3
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRAIN = ROOT / "results" / "benchmark" / "tkde" / "train"
DEFAULT_EXPERIENCE = ROOT / "results" / "buffers" / "tkde"
VARIANTS = (("base", "NeurQO"), ("batched", "NeurQO + Batched"), ("batchedcs", "NeurQO + Batched + CS"))
PROTOCOLS = (("bq", "base_query"), ("loo", "leave_one_out"), ("r", "random"))


def summarize(pairs):
    ws = sum(p for p, _ in pairs) / sum(r for _, r in pairs)
    gs = math.exp(sum(math.log(p / r) for p, r in pairs) / len(pairs))
    imp = sum(r < p for p, r in pairs)
    return f"{ws:.6f} / {gs:.6f} / {imp}/{len(pairs)} ({100.0 * imp / len(pairs):.2f}%)"


def policy_ms(payload: bytes, encoding: str) -> float:
    raw = zlib.decompress(payload) if encoding == "zlib" else payload
    return sum(float((event.get("timing_ms") or {}).get("policy") or 0.0) for event in json.loads(raw))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experience-root", type=Path, default=DEFAULT_EXPERIENCE)
    parser.add_argument("--csv", type=Path, default=TRAIN.parent / "stats_ceb" / "enhanced_stats_main_table_neurqo.csv")
    args = parser.parse_args()

    pg_path = TRAIN / "enhanced_stats_base_ra" / "reports" / "stats" / "postgres" / "baseline.json"
    pg = {q: v["official_charged_ms"] for q, v in json.loads(pg_path.read_text()).items()}
    out_rows = []
    for variant, label in VARIANTS:
        cells = {False: {}, True: {}}
        for short, protocol in PROTOCOLS:
            pairs = {False: [], True: []}
            for fold in "abc":
                run = f"enhanced_stats_{variant}_{short}{fold}p200i16"
                (episodes,) = glob.glob(str(TRAIN / run / "reports" / "stats" / "*formal-best*test*" / "episodes.csv"))
                db = sqlite3.connect(f"file:{args.experience_root / (run + '.sqlite')}?mode=ro", uri=True)
                for row in csv.DictReader(open(episodes)):
                    if row["is_warmup"] == "True":
                        continue
                    if row["cache_hit"] != "True":
                        raise RuntimeError(f"{run} {row['query_id']}: formal episode is not a cache replay")
                    hit = db.execute(
                        "SELECT db_events_payload, db_events_encoding, charged_runtime_ms FROM replay_cache "
                        "WHERE cache_id = ?", (row["cache_source"],)).fetchone()
                    if hit is None:
                        raise RuntimeError(f"{run} {row['query_id']}: cache entry {row['cache_source']} missing")
                    runtime = float(row["charged_wall_ms"])
                    if abs(hit[2] - runtime) > 1e-6:
                        raise RuntimeError(f"{run} {row['query_id']}: cache runtime mismatch")
                    base = pg[row["query_id"]]
                    pairs[False].append((base, runtime))
                    without = runtime
                    if row["status"] == "ok":
                        without = max(0.001, runtime - policy_ms(hit[0], hit[1]))
                    pairs[True].append((base, without))
                db.close()
            for without_inference in (False, True):
                cells[without_inference][protocol] = summarize(pairs[without_inference])
        for without_inference in (False, True):
            name = label + (" w/o inference time" if without_inference else "")
            out_rows.append({"method": name, **{f"STATS {p}": cells[without_inference][p] for _, p in PROTOCOLS}})
            print(f"{name:40s} | " + " | ".join(cells[without_inference][p] for _, p in PROTOCOLS))
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
