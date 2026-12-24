#!/usr/bin/env python3
"""TKDE Task 2 final table: WS and online-learning overhead per method (simulator, seeds 42-44).

Prints a Markdown table and writes the LaTeX body (new content, blue) to figs/online_sim_table.tex.
WS = sum PG time / sum learned execution time over the stream (training excluded), averaged over
seeds; overhead = retraining + detector/guard + buffer time in seconds, averaged over seeds.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "benchmark" / "tkde" / "online" / "enhanced_online_sim_final.json"
OUT = ROOT / "scripts" / "paper" / "figs" / "online_sim_table.tex"
WORKLOADS = {"stack2": "STACK", "job": "JOB", "stats": "STATS"}
GROUPS = [("Same architecture", ["ShiftHandler"]), ("Same-budget buffer", ["fifo", "reservoir"]),
          ("Cost-unbounded", ["keep_all"]), ("Reference", ["frozen"])]
LABEL = {"Ours": "Ours", "ShiftHandler": "ShiftHandler", "fifo": "FIFO", "reservoir": "Reservoir",
         "keep_all": "Keep-All", "frozen": "Frozen"}


def summarize(runs: dict[str, list[dict]]) -> tuple[float, list[float], float]:
    ws = [sum(r["pg_ms"] for r in R) / sum(r["learned_ms"] for r in R) for R in runs.values()]
    overhead = [sum(r["retrain_s"] + r["diagnose_s"] + r["buffer_s"] for r in R) for R in runs.values()]
    return st.mean(ws), ws, st.mean(overhead)


def main() -> None:
    data = json.loads(DATA.read_text())["workloads"]
    methods = ["Ours"] + [m for _, ms in GROUPS for m in ms]
    rows = {m: {w: summarize(data[w][m]) for w in WORKLOADS} for m in methods}
    best_ws = {w: max(rows[m][w][0] for m in methods) for w in WORKLOADS}
    retraining = [m for m in methods if m != "frozen"]
    best_oh = {w: min(rows[m][w][2] for m in retraining) for w in WORKLOADS}
    avg = {m: st.mean(rows[m][w][0] for w in WORKLOADS) for m in methods}

    header = "| Group | Method | " + " | ".join(f"{n} WS | {n} Overhead (s)" for n in WORKLOADS.values()) + " | Avg WS |"
    print(header)
    print("|" + "---|" * (3 + 2 * len(WORKLOADS)))
    group_of = {"Ours": "-"} | {m: g for g, ms in GROUPS for m in ms}
    for m in methods:
        cells = []
        for w in WORKLOADS:
            mean, seeds, oh = rows[m][w]
            ws = f"{mean:.3f} [{', '.join(f'{x:.3f}' for x in seeds)}]"
            cells += [f"**{ws}**" if mean == best_ws[w] else ws,
                      f"**{oh:.0f}**" if m in retraining and oh == best_oh[w] else f"{oh:.0f}"]
        print(f"| {group_of[m]} | {LABEL[m]} | " + " | ".join(cells) + f" | {avg[m]:.3f} |")

    lines = []
    for m in methods:
        cells = []
        for w in WORKLOADS:
            mean, _, oh = rows[m][w]
            cells.append(f"\\textbf{{{mean:.3f}}}" if mean == best_ws[w] else f"{mean:.3f}")
            cells.append(f"\\textbf{{{oh:.0f}}}" if m in retraining and oh == best_oh[w] else f"{oh:.0f}")
        avg_cell = f"\\textbf{{{avg[m]:.3f}}}" if avg[m] == max(avg.values()) else f"{avg[m]:.3f}"
        lines.append(f"{LABEL[m]} & " + " & ".join(cells) + f" & {avg_cell} \\\\")
        if m == "Ours":
            lines.append("\\midrule")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("{\\color{blue}\n" + "\n".join(lines) + "\n}\n")
    print(OUT)


if __name__ == "__main__":
    main()
