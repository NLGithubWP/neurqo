from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from revision_record import load_transferability


ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "scripts" / "paper" / "figs" / "task21_single_source_zero_shot_speedup.pdf"

WORKLOADS = ["job", "stack", "tpch"]
LABELS = {"job": "JOB", "stack": "STACK", "tpch": "TPC-H"}
FONT = {
    "label": 10.5,
    "legend": 7.6,
    "xtick": 8.8,
    "ytick": 8.8,
    "annot": 6.8,
}


def plot():
    bars = load_transferability()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    colors = {
        "same": "#fff97a",
        "mixed": "#8fd3ff",
        "job": "#f2a9d4",
        "stack": "#98f59a",
        "tpch": "#b58be8",
    }
    hatches = {
        "same": "//",
        "mixed": "oo",
        "job": ".",
        "stack": "xx",
        "tpch": "\\\\",
    }

    handles = {
        "same": Patch(facecolor=colors["same"], edgecolor="black", linewidth=1.4, hatch=hatches["same"], label="Same-wld"),
        "mixed": Patch(facecolor=colors["mixed"], edgecolor="black", linewidth=1.4, hatch=hatches["mixed"], label="Mixed-wld"),
        "job": Patch(facecolor=colors["job"], edgecolor="black", linewidth=1.4, hatch=hatches["job"], label="Zero-shot, src=JOB"),
        "stack": Patch(facecolor=colors["stack"], edgecolor="black", linewidth=1.4, hatch=hatches["stack"], label="Zero-shot, src=STACK"),
        "tpch": Patch(facecolor=colors["tpch"], edgecolor="black", linewidth=1.4, hatch=hatches["tpch"], label="Zero-shot, src=TPC-H"),
        "blank": Line2D([], [], linestyle="", linewidth=0, label=""),
    }

    fig, ax = plt.subplots(figsize=(3.2, 2.45))
    x = np.array([0.0, 0.90, 1.80])
    width = 0.15

    order_map = {
        "job": ["same", "mixed", "stack", "tpch"],
        "stack": ["same", "mixed", "job", "tpch"],
        "tpch": ["same", "mixed", "job", "stack"],
    }

    max_val = 0.0
    for i, tgt in enumerate(WORKLOADS):
        keys = order_map[tgt]
        offsets = (np.arange(len(keys)) - (len(keys) - 1) / 2.0) * width
        for off, key in zip(offsets, keys):
            val = float(bars[tgt][key])
            max_val = max(max_val, val)
            rects = ax.bar(
                x[i] + off,
                val,
                width,
                color=colors[key],
                edgecolor="black",
                linewidth=1.4,
                hatch=hatches[key],
            )

    ax.axhline(1.0, color="#6f6f6f", linewidth=1.2)
    ax.set_ylabel("Workload Speedup", fontsize=FONT["label"])
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[w] for w in WORKLOADS], fontsize=FONT["xtick"])
    ax.tick_params(axis="y", labelsize=FONT["ytick"])
    ax.set_ylim(0, max(2.1, max_val + 0.15))
    ax.set_yticks([0.5, 1.0, 1.5, 2.0])
    ax.grid(axis="y", color="#d9d9d9", linewidth=1.0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        handles=[handles["same"], handles["mixed"], handles["blank"], handles["job"], handles["stack"], handles["tpch"]],
        loc="upper center",
        bbox_to_anchor=(0.50, 1.35),
        ncol=2,
        fontsize=FONT["legend"],
        frameon=False,
        columnspacing=0.9,
        handlelength=1.3,
    )

    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.15, top=0.68)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved to {OUT_PATH}")


# TKDE extension -------------------------------------------------------------
# Adds STATS-CEB as a fourth target and a fourth zero-shot source. JOB / STACK / TPC-H bars come from
# all_record.md section 6 (unchanged); the STATS directions from the enhanced transfer runs
# (scripts/reproduce/neurqo/enhanced_transfer_stats_summary.py) and the STATS same-workload WS from the
# TKDE main table (NeurQO, random split). The STATS mixed-workload bar is the fold's mixed (JOB + STACK +
# TPC-H) policy further trained for two replay epochs on STATS-CEB's training queries (source MIXED).

TKDE_OUT = ROOT / "scripts" / "paper" / "figs" / "transfer_zero_shot_tkde.pdf"
TKDE_SUMMARY = ROOT / "results" / "benchmark" / "tkde" / "transfer" / "enhanced_transfer_summary.csv"
TKDE_MAIN = ROOT / "scripts" / "paper" / "figs" / "overall_performance_tkde.csv"
TKDE_BLUE = "#003399"


def load_tkde() -> dict[str, dict[str, float]]:
    import csv

    bars = load_transferability()
    bars["stats"] = {}
    names = {"JOB": "job", "STACK": "stack", "TPCH": "tpch", "STATS": "stats", "MIXED": "mixed"}
    with TKDE_SUMMARY.open() as handle:
        for row in csv.DictReader(handle):
            bars[names[row["target"]]][names[row["source"]]] = float(row["ws"])
    with TKDE_MAIN.open() as handle:
        (row,) = [r for r in csv.DictReader(handle) if r["Method"] == "NeurQO"]
    bars["stats"]["same"] = float(row["STATS Random"].split(" / ")[0])
    for target in ("job", "stack", "tpch", "stats"):
        if len(bars[target]) != 5:
            raise RuntimeError(f"incomplete transfer bars for {target}: {sorted(bars[target])}")
    return bars


def plot_tkde():
    """Same style as plot(); adds STATS-CEB as a fourth target and a fourth zero-shot source."""
    bars = load_tkde()
    workloads = ["job", "stack", "tpch", "stats"]
    labels = {**LABELS, "stats": "STATS-CEB"}
    colors = {
        "same": "#fff97a",
        "mixed": "#8fd3ff",
        "job": "#f2a9d4",
        "stack": "#98f59a",
        "tpch": "#b58be8",
        "stats": "#f4a261",
    }
    hatches = {
        "same": "//",
        "mixed": "oo",
        "job": ".",
        "stack": "xx",
        "tpch": "\\\\",
        "stats": "--",
    }
    names = {
        "same": "Same-wld",
        "mixed": "Mixed-wld",
        "job": "Zero-shot, src=JOB",
        "stack": "Zero-shot, src=STACK",
        "tpch": "Zero-shot, src=TPC-H",
        "stats": "Zero-shot, src=STATS-CEB",
    }
    handles = {
        key: Patch(facecolor=colors[key], edgecolor="black", linewidth=1.4, hatch=hatches[key], label=names[key])
        for key in colors
    }
    handles["blank"] = Line2D([], [], linestyle="", linewidth=0, label="")

    fig, ax = plt.subplots(figsize=(3.45, 1.80))
    x = np.array([0.0, 1.0, 2.0, 3.0])
    width = 0.15
    sources = ["job", "stack", "tpch", "stats"]
    max_val = 0.0
    for i, tgt in enumerate(workloads):
        keys = ["same", "mixed"] + [src for src in sources if src != tgt]
        offsets = (np.arange(len(keys)) - (len(keys) - 1) / 2.0) * width
        for off, key in zip(offsets, keys):
            val = float(bars[tgt][key])
            max_val = max(max_val, val)
            ax.bar(
                x[i] + off,
                val,
                width,
                color=colors[key],
                edgecolor="black",
                linewidth=1.4,
                hatch=hatches[key],
            )

    ax.axhline(1.0, color="#6f6f6f", linewidth=1.2)
    ax.set_ylabel("Workload\nSpeedup", fontsize=FONT["label"])
    ax.set_xticks(x)
    ax.set_xticklabels([labels[w] for w in workloads], fontsize=FONT["xtick"])
    ax.get_xticklabels()[-1].set_color(TKDE_BLUE)
    ax.tick_params(axis="y", labelsize=FONT["ytick"])
    ax.set_ylim(0, max(2.1, max_val + 0.15))
    ax.set_yticks([0.5, 1.0, 1.5, 2.0])
    ax.grid(axis="y", color="#d9d9d9", linewidth=1.0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend = ax.legend(
        handles=[handles["same"], handles["mixed"], handles["job"], handles["stack"],
                 handles["tpch"], handles["stats"]],
        loc="upper center",
        bbox_to_anchor=(0.45, 1.40),
        ncol=3,
        fontsize=FONT["legend"] - 0.4,
        frameon=False,
        columnspacing=0.6,
        handlelength=1.1,
        handletextpad=0.4,
    )
    legend.get_texts()[-1].set_color(TKDE_BLUE)

    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.15, top=0.74)
    fig.savefig(TKDE_OUT, dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved to {TKDE_OUT}")


if __name__ == "__main__":
    if "--tkde" in sys.argv:
        plot_tkde()
    else:
        plot()
