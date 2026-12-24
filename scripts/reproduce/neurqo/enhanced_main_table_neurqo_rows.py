#!/usr/bin/env python3
"""Main-table cells of the three NeurQO rows on JOB / STACK / TPC-H (TKDE extension).

All rows use the paper's PostgreSQL first-run baseline from results/benchmark/nqo/nqo_runs.csv, the
same denominator as every other non-learned / NeurQO cell of these columns.

* NeurQO            : nqo_runs.csv (method NQO), i.e. the existing main-table row (recomputed as a check).
* + Batched         : inference-only re-tests of the released checkpoints with the batched encoder,
                      results/benchmark/tkde/batched_encoder/enhanced_<w>/<protocol>/<fold>/
                      enhanced_batched_encoder_retest.json (charged_ms, inference_ms, status).
* + Batched + CS    : cost-sensitive retraining, formal-best test episodes of
                      results/benchmark/tkde/train/enhanced_<w>_batchedcs_* ;
                      inference = sum of kernel timing_ms.policy over the cached execution's db events
                      (run's experience database, read-only), as scripts/reproduce/neurqo/run.py does.

"w/o inference" subtracts inference only for status ok, exactly as the main-table builder does.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sqlite3
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from optimization.naming import ResultDictReader  # noqa: E402

TRAIN = ROOT / "results" / "benchmark" / "tkde" / "train"
BATCHED = ROOT / "results" / "benchmark" / "tkde" / "batched_encoder"
DEFAULT_EXPERIENCE = ROOT / "results" / "buffers" / "tkde"
WORKLOADS = {"JOB": ("base_query", "leave_one_out", "random"),
             "STACK": ("base_query", "leave_one_out", "random"),
             "TPCH": ("random",)}
SHORT = {"base_query": "bq", "leave_one_out": "loo", "random": "r"}


def summarize(pairs):
    ws = sum(p for p, _ in pairs) / sum(r for _, r in pairs)
    gs = math.exp(sum(math.log(p / r) for p, r in pairs) / len(pairs))
    imp = sum(r < p for p, r in pairs)
    return f"{ws:.6f} / {gs:.6f} / {imp}/{len(pairs)} ({100.0 * imp / len(pairs):.2f}%)"


def cells(records, pg):
    """records: (query_id, runtime_ms, inference_ms, ok) -> (with, without) cell strings."""
    with_inf = [(pg[q], rt) for q, rt, _, _ in records]
    without = [(pg[q], max(0.001, rt - inf) if ok else rt) for q, rt, inf, ok in records]
    return summarize(with_inf), summarize(without)


def policy_ms(payload: bytes, encoding: str) -> float:
    raw = zlib.decompress(payload) if encoding == "zlib" else payload
    return sum(float((e.get("timing_ms") or {}).get("policy") or 0.0) for e in json.loads(raw))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experience-root", type=Path, default=DEFAULT_EXPERIENCE)
    parser.add_argument("--csv", type=Path,
                        default=TRAIN.parent / "analysis" / "enhanced_main_table_neurqo_rows.csv")
    args = parser.parse_args()

    runs = list(ResultDictReader(open(ROOT / "results" / "benchmark" / "nqo" / "nqo_runs.csv")))
    qid = lambda row: os.path.basename(row["sql_path"])[:-4]
    pg = {(r["dataset"], qid(r)): float(r["runtime_ms"]) for r in runs if r["method"] == "PostgreSQL"}

    out = []
    for workload, protocols in WORKLOADS.items():
        wpg = {q: v for (w, q), v in pg.items() if w == workload}
        result = {}
        for protocol in protocols:
            original = [(qid(r), float(r["runtime_ms"]), float(r["inference_ms"]), r["status"] == "ok")
                        for r in runs if r["dataset"] == workload and r["protocol"] == protocol
                        and r["method"] == "NeurQO"]
            batched = []
            for path in sorted(glob.glob(str(BATCHED / f"enhanced_{workload.lower()}" / protocol / "*"
                                             / "enhanced_batched_encoder_retest.json"))):
                for r in json.load(open(path)):
                    if abs(float(r["pg_ms"]) - wpg[r["query_id"]]) > 1e-6:
                        raise RuntimeError(f"{path} {r['query_id']}: PG differs from nqo_runs.csv")
                    batched.append((r["query_id"], float(r["charged_ms"]), float(r["inference_ms"] or 0.0),
                                    r["status"] == "ok"))
            cs = []
            for fold in "abc":
                run = f"enhanced_{workload.lower()}_batchedcs_{SHORT[protocol]}{fold}p200i16"
                (episodes,) = glob.glob(str(TRAIN / run / "reports" / workload.lower()
                                            / "*formal-best*test*" / "episodes.csv"))
                db = sqlite3.connect(f"file:{args.experience_root / (run + '.sqlite')}?mode=ro", uri=True)
                for r in csv.DictReader(open(episodes)):
                    if r["is_warmup"] == "True":
                        continue
                    runtime = float(r["charged_wall_ms"])
                    if r["cache_hit"] == "True":
                        hit = db.execute("SELECT db_events_payload, db_events_encoding FROM replay_cache "
                                         "WHERE cache_id = ?", (r["cache_source"],)).fetchone()
                    else:
                        found = db.execute("SELECT db_events_payload, db_events_encoding, charged_runtime_ms "
                                           "FROM replay_cache WHERE query_id = ?", (r["query_id"],)).fetchall()
                        found = [x for x in found if abs(x[2] - runtime) < 1e-6]
                        hit = found[0] if len(found) == 1 else None
                    if hit is None:
                        raise RuntimeError(f"{run} {r['query_id']}: no unique cached execution")
                    cs.append((r["query_id"], runtime, policy_ms(hit[0], hit[1]), r["status"] == "ok"))
                db.close()
            for name, records in (("NeurQO", original), ("NeurQO + Batched", batched),
                                  ("NeurQO + Batched + CS", cs)):
                if {q for q, *_ in records} - set(wpg):
                    raise RuntimeError(f"{workload} {protocol} {name}: query without paper PG")
                result[(name, protocol)] = cells(records, wpg)
        for name in ("NeurQO", "NeurQO + Batched", "NeurQO + Batched + CS"):
            for k, suffix in ((0, ""), (1, " w/o inference time")):
                row = {"workload": workload, "method": name + suffix,
                       **{p: result[(name, p)][k] for p in protocols}}
                out.append(row)
                print(f"{workload:5s} {name + suffix:40s} | " + " | ".join(row[p] for p in protocols))
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["workload", "method", "base_query", "leave_one_out", "random"]
    with args.csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n", restval="")
        writer.writeheader()
        writer.writerows(out)
    print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
