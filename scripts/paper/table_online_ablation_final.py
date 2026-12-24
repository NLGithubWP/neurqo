#!/usr/bin/env python3
"""TKDE online policy maintenance: ablation table aligned with the final table (simulator, seeds 42-44).

Rows (same definitions as table_online_sim.py; WS = sum PG / sum learned execution time over the
900 stream queries, mean over seeds; overhead = retraining + benefit check + buffer time in s):
* Ours, ShiftHandler          -> final runs (enhanced_online_sim_final.json), identical to the main table;
* w/o benefit check          -> lean_cs2 runs with tag _abl2 (no rollback guard);
* w/o data selection         -> rbl_cs2 runs with tag _abl2 (buffer + all windows since the last retrain);
* w/o warm-up retraining     -> rbl_lean runs (chain50, no retraining in the first 2 windows).
The _abl2 runs were executed on an idle machine with the setting of the final runs (default threads,
three workloads in parallel), so their overhead is comparable with the final Ours.
Snapshots the runs to results/benchmark/tkde/online/enhanced_online_sim_ablation_final.json, prints Markdown, and writes
the LaTeX body to figs/online_ablation_table.tex.
"""
from __future__ import annotations

import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "benchmark" / "tkde" / "online"
FINAL = BASE / "enhanced_online_sim_final.json"
SNAPSHOT = BASE / "enhanced_online_sim_ablation_final.json"
OUT = ROOT / "scripts" / "paper" / "figs" / "online_ablation_table.tex"
WORKLOADS = {"job": ("job_online", "JOB"), "stack2": ("stack_online2", "STACK"), "stats": ("stats_online", "STATS")}
FROM_RUNS = {"w/o benefit check": "cbp_shtrig_lean_cs2_m50_sim_abl2",
             "w/o data selection": "cbp_shtrig_rbl_cs2_m50_sim_abl2",
             "w/o warm-up retraining": "cbp_shtrig_rbl_lean_m50_sim"}
METHODS = ["Ours", "w/o benefit check", "w/o data selection", "w/o warm-up retraining", "ShiftHandler"]
KEYS = ("learned_ms", "pg_ms", "retrain_s", "diagnose_s", "buffer_s", "retrained", "queries", "phase")


def fetch_runs(key: str, tag: str, run: str) -> dict[str, list[dict]]:
    folder = BASE / key / "runs"  # released per-window records (<run>/windows.jsonl)
    names = [d.name for d in folder.iterdir() if d.is_dir()]
    runs = sorted(n for n in names if re.sub(r"_s\d+$", "", n) == f"enhanced_{tag}_a5_{run}")
    out = {}
    for name in runs:
        text = (folder / name / "windows.jsonl").read_text()
        out[name] = [{k: r.get(k, 0) for k in KEYS} for r in map(json.loads, filter(str.strip, text.splitlines()))]
    if len(out) != 3 or any(len(v) != 18 for v in out.values()):
        raise SystemExit(f"incomplete runs for {tag} {run}: { {k: len(v) for k, v in out.items()} }")
    return out


def summarize(runs: dict[str, list[dict]]) -> tuple[float, list[float], float]:
    ws = [sum(r["pg_ms"] for r in R) / sum(r["learned_ms"] for r in R) for R in runs.values()]
    overhead = [sum(r["retrain_s"] + r["diagnose_s"] + r["buffer_s"] for r in R) for R in runs.values()]
    return st.mean(ws), ws, st.mean(overhead)


def main() -> None:
    final = json.loads(FINAL.read_text())["workloads"]
    data = {w: {"Ours": final[w]["Ours"], "ShiftHandler": final[w]["ShiftHandler"]} for w in WORKLOADS}
    for w, (tag, _) in WORKLOADS.items():
        for label, run in FROM_RUNS.items():
            data[w][label] = fetch_runs(w, tag, run)
    SNAPSHOT.write_text(json.dumps({"description": __doc__, "workloads": data}))
    rows = {m: {w: summarize(data[w][m]) for w in WORKLOADS} for m in METHODS}
    avg = {m: st.mean(rows[m][w][0] for w in WORKLOADS) for m in METHODS}
    names = [name for _, name in WORKLOADS.values()]
    print("| Method | " + " | ".join(f"{n} WS | {n} Overhead (s)" for n in names) + " | Avg WS |")
    print("|" + "---|" * (2 + 2 * len(names)))
    lines = []
    for m in METHODS:
        md, tex = [], []
        for w in WORKLOADS:
            mean, seeds, oh = rows[m][w]
            md += [f"{mean:.3f} [{', '.join(f'{x:.3f}' for x in seeds)}]", f"{oh:.0f}"]
            tex += [f"{mean:.3f}", f"{oh:.0f}"]
        print(f"| {m} | " + " | ".join(md) + f" | {avg[m]:.3f} |")
        lines.append(f"{m} & " + " & ".join(tex) + f" & {avg[m]:.3f} \\\\")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(SNAPSHOT)
    print(OUT)


if __name__ == "__main__":
    main()
