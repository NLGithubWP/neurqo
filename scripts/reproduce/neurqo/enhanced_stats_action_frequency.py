#!/usr/bin/env python3
"""STATS-CEB row of the hierarchical action-frequency figure (TKDE extension).

Same definitions as the JOB/STACK rows: deterministic
predictions of the selected NeurQO checkpoints (formal-best test episodes, original-encoder policy,
main-table row ``NeurQO``) on the test queries, union of the three folds per protocol. Every round
(``split`` or ``final`` db event) contributes one Dec, one Enum, and one execution decision; Sched is
counted only on rounds whose Dec action is ``apply``. Each head is normalized within a protocol, and
``mean`` is the equally weighted macro-average over base-query, leave-one-out, and random.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sqlite3
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRAIN = ROOT / "results" / "benchmark" / "tkde" / "train"
DEFAULT_EXPERIENCE = ROOT / "results" / "buffers" / "tkde"
DEFAULT_OUT = ROOT / "results" / "benchmark" / "tkde" / "stats_ceb" / "enhanced_stats_action_frequency.json"
PROTOCOLS = (("bq", "base_query"), ("loo", "leave_one_out"), ("r", "random"))


def execution(action: dict) -> str:
    lip = action.get("filter_action") not in (None, "none")
    aja = action.get("ajoin_action") not in (None, "off")
    return {(False, False): "None", (True, False): "Filter", (False, True): "AJoin", (True, True): "Filter+AJoin"}[(lip, aja)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experience-root", type=Path, default=DEFAULT_EXPERIENCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    per_protocol = {}
    for short, protocol in PROTOCOLS:
        counts = {"dec": Counter(), "sched": Counter(), "enum": Counter(), "exec": Counter()}
        queries = 0
        for fold in "abc":
            run = f"enhanced_stats_base_{short}{fold}p200i16"
            (episodes,) = glob.glob(str(TRAIN / run / "reports" / "stats" / "*formal-best*test*" / "episodes.csv"))
            db = sqlite3.connect(f"file:{args.experience_root / (run + '.sqlite')}?mode=ro", uri=True)
            for row in csv.DictReader(open(episodes)):
                if row["is_warmup"] == "True":
                    continue
                payload, encoding = db.execute(
                    "SELECT db_events_payload, db_events_encoding FROM replay_cache WHERE cache_id = ?",
                    (row["cache_source"],)).fetchone()
                events = json.loads(zlib.decompress(payload) if encoding == "zlib" else payload)
                queries += 1
                for event in events:
                    if event.get("phase") not in ("split", "final"):
                        continue
                    action = event["action"]
                    split = action["dec_action"] == "apply"
                    if split != (event["phase"] == "split"):
                        raise RuntimeError(f"{run} {row['query_id']}: dec action does not match the event phase")
                    counts["dec"]["Split" if split else "Non-split"] += 1
                    if split:
                        counts["sched"][f"{float(action['sched_alpha']):.1f}"] += 1
                    counts["enum"]["Default" if action["enum_action"] == "native" else "TOPK"] += 1
                    counts["exec"][execution(action)] += 1
        per_protocol[protocol] = {
            "queries": queries,
            "denominators": {head: sum(c.values()) for head, c in counts.items()},
            "frequency": {head: {k: v / sum(c.values()) for k, v in c.items()} for head, c in counts.items()},
        }

    keys = {
        "dec": ("Split", "Non-split"),
        "sched": ("0.0", "0.5", "1.0"),
        "enum": ("Default", "TOPK"),
        "exec": ("None", "Filter", "AJoin", "Filter+AJoin"),
    }
    mean = {
        head: {k: sum(per_protocol[p]["frequency"][head].get(k, 0.0) for _, p in PROTOCOLS) / len(PROTOCOLS) for k in ks}
        for head, ks in keys.items()
    }
    out = {"definition": __doc__.strip(), "per_protocol": per_protocol, "mean": mean}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    for head, ks in keys.items():
        cells = "  ".join(
            f"{k}: " + "/".join(f"{100 * per_protocol[p]['frequency'][head].get(k, 0.0):.1f}" for _, p in PROTOCOLS)
            + f" (mean {100 * mean[head][k]:.1f})"
            for k in ks)
        print(f"{head:5s} {cells}")
    print("denominators", {p: v["denominators"] for p, v in per_protocol.items()})
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
