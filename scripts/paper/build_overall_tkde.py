#!/usr/bin/env python3
"""TKDE Overall performance table: the SIGMOD table plus STATS-CEB columns and the NeurQO variant rows.

Cells are `WS / GS / Imp` (first run vs first run), exactly as in the SIGMOD table.

Sources
* JOB / STACK / TPC-H baseline rows: results/benchmark/overall_performance_comparison.csv (unchanged).
* NeurQO, + Batched, + Batched + CS on JOB / STACK / TPC-H (paper PG):
  scripts/reproduce/neurqo/enhanced_main_table_neurqo_rows.py -> analysis/enhanced_main_table_neurqo_rows.csv
* STATS non-learned: action profiles on all 141 queries vs the 2026-12-10 NeurQO-pipeline PG baseline
  (QuerySplit, LIP (Sel.), AJA (Cons.), TOP-5 from the 2026-12-10 collection; LIP (Full), AJA (Aggr.),
  TOP-10 from the 2026-12-13 run). Same cell in every protocol column, as for JOB / STACK.
* STATS learned: scripts/reproduce/common/summarize_stats_learned.py (baselines' own first-run PG).
* STATS NeurQO rows: scripts/reproduce/neurqo/enhanced_stats_main_table.py.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPLORE = ROOT / "results" / "benchmark" / "tkde"
OLD = ROOT / "results" / "benchmark" / "overall_performance_comparison.csv"
NQO_ROWS = EXPLORE / "analysis" / "enhanced_main_table_neurqo_rows.csv"
STATS_NQO = EXPLORE / "stats_ceb" / "enhanced_stats_main_table_neurqo.csv"
STATS_LEARNED = ROOT / "results" / "benchmark" / "tkde" / "stats_baselines" / "learned_main_table_cells.csv"
STATS_PG = EXPLORE / "train" / "enhanced_stats_base_ra" / "reports" / "stats" / "postgres" / "baseline.json"
STATS_EPISODES = (EXPLORE / "train" / "enhanced_stats_base_ra" / "reports" / "stats" / "actions" / "episodes.csv",
                  EXPLORE / "stats_ceb" / "enhanced_stats_main_baselines_actions_missing_episodes.csv")
OUT = ROOT / "scripts" / "paper" / "figs" / "overall_performance_tkde"
PROTOCOLS = (("base_query", "Base-query"), ("leave_one_out", "Leave-one-out"), ("random", "Random"))
NON_LEARNED = {"query_split": "QuerySplit", "lip_selective": "LIP (Sel.)", "lip_full": "LIP (Full)",
               "aja_conservative": "AJA (Cons.)", "aja_aggressive": "AJA (Aggr.)", "top5": "TOP-5 (DP)",
               "top10": "TOP-10 (DP)"}
NQO_LABELS = ["NeurQO", "NeurQO w/o inference time", "NeurQO + Batched", "NeurQO + Batched w/o inference time",
              "NeurQO + Batched + CS", "NeurQO + Batched + CS w/o inference time"]


def read(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def cell(pairs) -> str:
    ws = sum(p for p, _ in pairs) / sum(r for _, r in pairs)
    gs = math.exp(sum(math.log(p / r) for p, r in pairs) / len(pairs))
    imp = sum(r < p for p, r in pairs)
    return f"{ws:.6f} / {gs:.6f} / {imp}/{len(pairs)} ({100.0 * imp / len(pairs):.2f}%)"


def stats_non_learned() -> dict[str, str]:
    pg = {q: v["official_charged_ms"] for q, v in json.loads(STATS_PG.read_text()).items()}
    runs: dict[str, dict[str, float]] = {}
    for path in STATS_EPISODES:
        for row in read(path):
            if row["is_warmup"] != "True" and row["profile"] in NON_LEARNED:
                runs.setdefault(row["profile"], {})[row["query_id"]] = float(row["charged_wall_ms"])
    out = {}
    for profile, label in NON_LEARNED.items():
        have = runs[profile]
        if set(have) != set(pg):
            raise RuntimeError(f"STATS {label}: {len(have)}/{len(pg)} queries")
        out[label] = cell([(pg[q], have[q]) for q in sorted(pg)])
    return out


def main() -> None:
    old = read(OLD)
    columns = [c for c in old[0] if c not in ("Category", "Method")]
    stats_cols = [f"STATS {name}" for _, name in PROTOCOLS]
    table: dict[str, dict[str, str]] = {}
    category: dict[str, str] = {}
    for row in old:
        if row["Category"] in ("NQO", "NeurQO"):  # replaced by the NeurQO variant rows
            continue
        table[row["Method"]] = {c: row[c] for c in columns}
        category[row["Method"]] = row["Category"]

    for row in read(NQO_ROWS):
        workload = {"JOB": "JOB", "STACK": "STACK", "TPCH": "TPC-H"}[row["workload"]]
        target = table.setdefault(row["method"], {})
        category[row["method"]] = "NeurQO"
        for key, name in PROTOCOLS:
            if f"{workload} {name}" in columns:
                target[f"{workload} {name}"] = row[key]

    for label, value in stats_non_learned().items():
        for col in stats_cols:
            table[label][col] = value
    for row in read(STATS_LEARNED):
        method = row["method"].replace(" (w/o inference)", " w/o inference time")
        for (key, name), col in zip(PROTOCOLS, stats_cols):
            table[method][col] = row[f"STATS {key}"]
    for row in read(STATS_NQO):
        for (key, name), col in zip(PROTOCOLS, stats_cols):
            table[row["method"]][col] = row[f"STATS {key}"]

    all_cols = columns + stats_cols
    order = [m for m in table if category[m] == "Learned"] + [m for m in table if category[m] == "Non-learned"] + NQO_LABELS
    missing = [(m, c) for m in order for c in all_cols if not table[m].get(c)]
    if missing:
        raise RuntimeError(f"missing cells: {missing[:5]}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["Category", "Method", *all_cols])
        for m in order:
            writer.writerow([category[m], m, *(table[m][c] for c in all_cols)])
    lines = ["| Category | Method | " + " | ".join(all_cols) + " |", "|" + " --- |" * (2 + len(all_cols))]
    lines += [f"| {category[m]} | {m} | " + " | ".join(table[m][c] for c in all_cols) + " |" for m in order]
    ws_lines = ["| Category | Method | " + " | ".join(all_cols) + " |", "|" + " --- |" * (2 + len(all_cols))]
    ws_lines += [f"| {category[m]} | {m} | " + " | ".join(f"{float(table[m][c].split(' / ')[0]):.3f}" for c in all_cols) + " |"
                 for m in order]
    OUT.with_suffix(".md").write_text(
        "# Overall performance (TKDE: + STATS-CEB, + NeurQO variants)\n\n"
        "Cells: `WS / GS / Imp`, first run vs first run. Generated by `scripts/paper/build_overall_tkde.py`.\n\n"
        + "\n".join(lines) + "\n\n## WS only\n\n" + "\n".join(ws_lines) + "\n")
    print("\n".join(ws_lines))
    print(OUT.with_suffix(".md"))


if __name__ == "__main__":
    main()
