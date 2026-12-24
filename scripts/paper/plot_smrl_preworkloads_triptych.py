"""Render JOB / STACK / TPCH average delta plots side-by-side in one PDF.

The three panels share the same physical bar width (and bar spacing) by setting
each subplot's axes width proportional to its query count via gridspec
``width_ratios``. TPCH ends up as a narrow panel rather than a stretched-out
one with sparse bars.

"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
PAPER_FIG = ROOT / "scripts" / "paper"

from common import FONT_CFG  # noqa: E402
from revision_record import load_per_query_panels  # noqa: E402

WINDOW = 9
RIGHT_AXIS_OUTER_POS = 1.14
JOIN_LABELPAD = 0
INTER_LABELPAD = 4
OUT_DIR = PAPER_FIG / "figs"
WORKLOADS = ["JOB", "STACK", "TPCH"]

# Tuning knobs --------------------------------------------------------------
PER_QUERY_IN = 0.045   # physical inches per query (== bar+gap stride)
MIN_AXES_IN = 0.1      # keep TPCH readable without making its bars look too wide
LEFT_PAD_IN = 0.55     # space for left ylabel + ticks per panel
RIGHT_PAD_INNER = 0.36
RIGHT_PAD_OUTER = 0.5
FIG_HEIGHT_IN = 2.65
BAR_WIDTH = 0.85       # axes-fraction; with PER_QUERY_IN this fixes physical width
WSPACE = 0.15          # subplot horizontal gap (relative to mean axes width)
OUTER_RIGHT_POS = 1.5
DELTA_TICK_COLOR = "#1f6f43"
LEGEND_HANDLES = [
    Patch(facecolor="#2ecc71", edgecolor="none", label="Faster"),
    Patch(facecolor="#e74c3c", edgecolor="none", label="Slower"),
    Line2D(
        [0],
        [0],
        color="#3498db",
        linestyle="-",
        marker="o",
        markerfacecolor="white",
        linewidth=1.8,
        markersize=3.2,
        label="# joins",
    ),
    Line2D(
        [0],
        [0],
        color="#e67e22",
        linestyle=(0, (5, 2.5)),
        marker="^",
        markerfacecolor="white",
        linewidth=1.8,
        markersize=3.4,
        label="Inter. rows",
    ),
]


def smooth(values: np.ndarray, window: int = WINDOW) -> np.ndarray:
    if len(values) == 0 or window <= 1:
        return values
    return np.convolve(values, np.ones(window) / window, mode="same")


def collect_panel(workload: str) -> dict:
    record_workload = "TPC-H" if workload == "TPCH" else workload
    rows = load_per_query_panels()[record_workload]
    qids = [row["qid"] for row in rows]
    delta_s = np.array([row["delta_s"] for row in rows], dtype=float)
    delta_min = np.array([row["delta_min"] for row in rows], dtype=float)
    delta_max = np.array([row["delta_max"] for row in rows], dtype=float)

    join_counts = np.array([row["join_count"] for row in rows], dtype=float)
    inter_rows = np.array([row["intermediate_rows"] for row in rows], dtype=float)
    join_smooth = smooth(join_counts)
    inter_safe = np.where(inter_rows > 0, inter_rows, 1.0)
    inter_smooth = np.where(smooth(inter_safe) < 1, 1.0, smooth(inter_safe))

    return {
        "workload": workload,
        "qids": qids,
        "delta_s": delta_s,
        "delta_min": delta_min,
        "delta_max": delta_max,
        "join_smooth": join_smooth,
        "inter_smooth": inter_smooth,
    }


def main() -> None:
    panels = [collect_panel(w) for w in WORKLOADS]
    n_queries = [len(p["qids"]) for p in panels]

    # Use a shared y-range so the y=0 baseline aligns across all panels.
    global_ymin = min(float(np.min(p["delta_min"])) for p in panels)
    global_ymax = max(float(np.max(p["delta_max"])) for p in panels)
    y_pad = max(0.05 * (global_ymax - global_ymin), 0.5)
    global_ymin -= y_pad
    global_ymax += y_pad

    # Each panel's *axes* width is proportional to its query count, so a single
    # BAR_WIDTH (axes-fraction) renders to the same physical thickness in all
    # three subplots. Then add fixed left/right pads for labels.
    # axes_widths = [max(MIN_AXES_IN, n * PER_QUERY_IN) for n in n_queries]
    axes_widths = [n * PER_QUERY_IN for n in n_queries]

    panel_widths = [
        w + LEFT_PAD_IN + (RIGHT_PAD_OUTER if i == len(axes_widths) - 1 else RIGHT_PAD_INNER)
        for i, w in enumerate(axes_widths)
    ]
    fig_w = sum(panel_widths) + 0.4

    fig = plt.figure(figsize=(fig_w, FIG_HEIGHT_IN))
    gs = fig.add_gridspec(1, len(panels), width_ratios=axes_widths, wspace=WSPACE)

    axes = []

    for idx, data in enumerate(panels):
        ax = fig.add_subplot(gs[0, idx])
        axes.append(ax)
        x = np.arange(len(data["qids"]))
        delta_s = data["delta_s"]
        colors = np.where(delta_s >= 0, "#2ecc71", "#e74c3c")
        bars = ax.bar(
            x,
            delta_s,
            color=colors,
            edgecolor="none",
            width=BAR_WIDTH,
            zorder=2,
        )
        yerr = np.vstack(
            [
                np.maximum(delta_s - data["delta_min"], 0.0),
                np.maximum(data["delta_max"] - delta_s, 0.0),
            ]
        )
        ax.errorbar(
            x,
            delta_s,
            yerr=yerr,
            fmt="none",
            ecolor="black",
            elinewidth=0.9,
            capsize=1.8,
            capthick=0.9,
            zorder=3,
        )
        ax.axhline(y=0, color="black", linewidth=0.8, zorder=3)
        ax.grid(True, linestyle="--", alpha=0.35, zorder=0)
        if len(x) > 0:
            ax.set_xlim(-0.5, len(x) - 0.5)
        ax.set_ylim(global_ymin, global_ymax)
        ax.set_xlabel("Query Index", fontsize=FONT_CFG["label"])
        ax.set_title(
            "TPC-H" if data["workload"] == "TPCH" else data["workload"],
            fontsize=FONT_CFG["title"],
            pad=4,
        )
        if idx == 0:
            ax.set_ylabel(
                "End-to-End Time\nReduction vs. PG (s)",
                fontsize=FONT_CFG["label"],
            )
        ax.tick_params(axis="x", labelsize=FONT_CFG["xtick"])
        ax.tick_params(axis="y", labelsize=FONT_CFG["ytick"], labelcolor=DELTA_TICK_COLOR)
        if data["workload"] == "TPCH":
            ax.set_yticks([0, 10, 20])
        ax.spines["top"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax2 = ax.twinx()
        line1 = ax2.plot(
            x,
            data["join_smooth"],
            color="#3498db",
            linestyle="-",
            marker="o",
            markevery=WINDOW,
            markersize=2.8,
            markerfacecolor="white",
            markeredgewidth=0.7,
            linewidth=1.8,
            alpha=0.95,
            zorder=4,
        )[0]
        if idx == len(panels) - 1:
            ax2.set_ylabel(
                "# joins",
                fontsize=FONT_CFG["label"],
                color="#3498db",
                labelpad=JOIN_LABELPAD,
            )
            ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax2.tick_params(axis="y", labelcolor="#3498db", labelsize=FONT_CFG["ytick"], pad=1)
        ax2.spines["top"].set_visible(False)
        ax2.spines["left"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        ax3 = ax.twinx()
        ax3.spines["right"].set_position(("axes", OUTER_RIGHT_POS))
        line2 = ax3.plot(
            x,
            data["inter_smooth"],
            color="#e67e22",
            linestyle=(0, (5, 2.5)),
            marker="^",
            markevery=WINDOW,
            markersize=3.0,
            markerfacecolor="white",
            markeredgewidth=0.7,
            linewidth=1.8,
            alpha=0.95,
            zorder=4,
        )[0]
        ax3.set_yscale("log")
        ax3.set_ylim(1e2, 1e7)
        if idx == len(panels) - 1:
            ax3.set_ylabel(
                "Intermediate rows (log)",
                fontsize=FONT_CFG["label"],
                color="#e67e22",
                labelpad=INTER_LABELPAD,
            )
            ax3.tick_params(axis="y", labelcolor="#e67e22", labelsize=FONT_CFG["ytick"], pad=2)
        else:
            ax3.tick_params(axis="y", which="both", right=False, labelright=False)
            ax3.set_yticks([])
            ax3.set_yticks([], minor=True)
        ax3.spines["top"].set_visible(False)
        ax3.spines["left"].set_visible(False)
        ax3.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.055, right=0.92, bottom=0.30, top=0.85, wspace=WSPACE)
    fig.legend(
        handles=LEGEND_HANDLES,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=4,
        frameon=False,
        fontsize=FONT_CFG["legend"] + 2,
        columnspacing=1.8,
        handlelength=2.5,
        handletextpad=0.6,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "smrl_action_delta_all_avg.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")
    print(f"WINDOW={WINDOW} (smoothing window from main script)")


# TKDE extension -------------------------------------------------------------
# STATS-CEB row, rendered as a separate PDF placed below the original figure (which stays
# unchanged).  Data: scripts/reproduce/neurqo/enhanced_stats_per_query.py.
STATS_PER_QUERY = ROOT / "results" / "benchmark" / "tkde" / "stats_ceb" / "enhanced_stats_per_query.csv"
TKDE_BLUE = "#003399"


def main_stats_row() -> None:
    import csv

    rows = list(csv.DictReader(open(STATS_PER_QUERY)))
    rows.sort(key=lambda row: (float(row["pg_s"]), row["query"]))
    delta_s = np.array([float(r["mean_delta_s"]) for r in rows])
    delta_min = np.array([float(r["min_delta_s"]) for r in rows])
    delta_max = np.array([float(r["max_delta_s"]) for r in rows])
    join_smooth = smooth(np.array([float(r["joins"]) for r in rows]))
    inter = np.array([float(r["intermediate_rows"]) for r in rows])
    inter_smooth = smooth(np.where(inter > 0, inter, 1.0))
    inter_smooth = np.where(inter_smooth < 1, 1.0, inter_smooth)

    # Same total width as the original three-panel figure, so both rows share one scale.
    n_orig = [len(collect_panel(w)["qids"]) for w in WORKLOADS]
    orig_w = sum(n * PER_QUERY_IN for n in n_orig) + LEFT_PAD_IN * len(n_orig) \
        + RIGHT_PAD_INNER * (len(n_orig) - 1) + RIGHT_PAD_OUTER + 0.4
    fig = plt.figure(figsize=(orig_w, FIG_HEIGHT_IN))
    ax = fig.add_subplot(1, 1, 1)
    x = np.arange(len(rows))
    ax.bar(x, delta_s, color=np.where(delta_s >= 0, "#2ecc71", "#e74c3c"), edgecolor="none", width=BAR_WIDTH, zorder=2)
    ax.errorbar(
        x, delta_s,
        yerr=np.vstack([np.maximum(delta_s - delta_min, 0.0), np.maximum(delta_max - delta_s, 0.0)]),
        fmt="none", ecolor="black", elinewidth=0.9, capsize=1.8, capthick=0.9, zorder=3,
    )
    ax.axhline(y=0, color="black", linewidth=0.8, zorder=3)
    ax.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax.set_xlim(-0.5, len(x) - 0.5)
    pad = max(0.05 * (delta_max.max() - delta_min.min()), 0.5)
    ax.set_ylim(delta_min.min() - pad, delta_max.max() + pad)
    ax.set_xlabel("Query Index", fontsize=FONT_CFG["label"])
    ax.set_title("STATS-CEB", fontsize=FONT_CFG["title"], pad=4, color=TKDE_BLUE)
    ax.set_ylabel("End-to-End Time\nReduction vs. PG (s)", fontsize=FONT_CFG["label"])
    ax.tick_params(axis="x", labelsize=FONT_CFG["xtick"])
    ax.tick_params(axis="y", labelsize=FONT_CFG["ytick"], labelcolor=DELTA_TICK_COLOR)
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)

    ax2 = ax.twinx()
    ax2.plot(x, join_smooth, color="#3498db", linestyle="-", marker="o", markevery=WINDOW, markersize=2.8,
             markerfacecolor="white", markeredgewidth=0.7, linewidth=1.8, alpha=0.95, zorder=4)
    ax2.set_ylabel("# joins", fontsize=FONT_CFG["label"], color="#3498db", labelpad=JOIN_LABELPAD)
    ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.tick_params(axis="y", labelcolor="#3498db", labelsize=FONT_CFG["ytick"], pad=1)
    for side in ("top", "left", "right"):
        ax2.spines[side].set_visible(False)

    ax3 = ax.twinx()
    ax3.spines["right"].set_position(("axes", 1.045))
    ax3.plot(x, inter_smooth, color="#e67e22", linestyle=(0, (5, 2.5)), marker="^", markevery=WINDOW, markersize=3.0,
             markerfacecolor="white", markeredgewidth=0.7, linewidth=1.8, alpha=0.95, zorder=4)
    ax3.set_yscale("log")
    ax3.set_ylim(1e2, max(1e7, 10 ** np.ceil(np.log10(inter_smooth.max()))))
    ax3.set_ylabel("Intermediate rows (log)", fontsize=FONT_CFG["label"], color="#e67e22", labelpad=INTER_LABELPAD)
    ax3.tick_params(axis="y", labelcolor="#e67e22", labelsize=FONT_CFG["ytick"], pad=2)
    for side in ("top", "left", "right"):
        ax3.spines[side].set_visible(False)

    fig.subplots_adjust(left=0.055, right=0.92, bottom=0.30, top=0.85)
    out_path = OUT_DIR / "smrl_action_delta_stats_tkde.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def _stats_panel() -> dict:
    import csv

    rows = list(csv.DictReader(open(STATS_PER_QUERY)))
    rows.sort(key=lambda row: (float(row["pg_s"]), row["query"]))
    inter = np.array([float(r["intermediate_rows"]) for r in rows])
    inter_smooth = smooth(np.where(inter > 0, inter, 1.0))
    return {
        "workload": "STATS-CEB",
        "qids": [r["query"] for r in rows],
        "delta_s": np.array([float(r["mean_delta_s"]) for r in rows]),
        "delta_min": np.array([float(r["min_delta_s"]) for r in rows]),
        "delta_max": np.array([float(r["max_delta_s"]) for r in rows]),
        "join_smooth": smooth(np.array([float(r["joins"]) for r in rows])),
        "inter_smooth": np.where(inter_smooth < 1, 1.0, inter_smooth),
    }


# One-row layout at the printed size (included at \textwidth = 516 pt = 7.16 in), so font sizes are final.
ROW_W_IN = 7.10
ROW_LEFT_IN = 0.40     # left ylabel + delta ticks (first panel only; the delta axis is shared)
ROW_RIGHT_IN = 0.80    # joins + intermediate-rows axes (last panel only; both axes are shared)
ROW_GAP_IN = 0.13
ROW_AX_H_IN = 1.0
ROW_BOTTOM_IN = 0.30
ROW_TOP_IN = 0.36      # panel title + legend
ROW_FONT = {"tick": 7, "label": 7.5, "title": 8, "legend": 7.5}


def main_one_row() -> None:
    """JOB, STACK, TPC-H, and STATS-CEB in a single row (TKDE version of the figure)."""
    panels = [collect_panel(w) for w in WORKLOADS] + [_stats_panel()]
    n_queries = [len(p["qids"]) for p in panels]
    ymin = min(float(np.min(p["delta_min"])) for p in panels)
    ymax = max(float(np.max(p["delta_max"])) for p in panels)
    y_pad = max(0.05 * (ymax - ymin), 0.5)
    ymin, ymax = ymin - y_pad, ymax + y_pad
    join_max = np.ceil(max(float(np.max(p["join_smooth"])) for p in panels))
    inter_max = 10 ** np.ceil(np.log10(max(float(np.max(p["inter_smooth"])) for p in panels)))

    per_query = (ROW_W_IN - ROW_LEFT_IN - ROW_RIGHT_IN - ROW_GAP_IN * (len(panels) - 1)) / sum(n_queries)
    fig_h = ROW_BOTTOM_IN + ROW_AX_H_IN + ROW_TOP_IN
    fig = plt.figure(figsize=(ROW_W_IN, fig_h))
    left = ROW_LEFT_IN
    for idx, data in enumerate(panels):
        width = n_queries[idx] * per_query
        ax = fig.add_axes([left / ROW_W_IN, ROW_BOTTOM_IN / fig_h, width / ROW_W_IN, ROW_AX_H_IN / fig_h])
        left += width + ROW_GAP_IN
        first, last = idx == 0, idx == len(panels) - 1
        x = np.arange(n_queries[idx])
        delta_s = data["delta_s"]
        ax.bar(x, delta_s, color=np.where(delta_s >= 0, "#2ecc71", "#e74c3c"), edgecolor="none",
               width=BAR_WIDTH, zorder=2)
        ax.errorbar(x, delta_s,
                    yerr=np.vstack([np.maximum(delta_s - data["delta_min"], 0.0),
                                    np.maximum(data["delta_max"] - delta_s, 0.0)]),
                    fmt="none", ecolor="black", elinewidth=0.4, capsize=0.6, capthick=0.4, zorder=3)
        ax.axhline(y=0, color="black", linewidth=0.5, zorder=3)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5, zorder=0)
        ax.set_xlim(-0.5, len(x) - 0.5)
        ax.set_ylim(ymin, ymax)
        ax.set_yticks([0, 10, 20, 30])
        if len(x) < 50:
            ax.set_xticks([0, 20])
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        name = {"TPCH": "TPC-H"}.get(data["workload"], data["workload"])
        ax.set_title(name, fontsize=ROW_FONT["title"], pad=2,
                     color=TKDE_BLUE if name == "STATS-CEB" else "black")
        ax.tick_params(axis="x", labelsize=ROW_FONT["tick"], length=1.5, width=0.5, pad=1)
        ax.tick_params(axis="y", labelsize=ROW_FONT["tick"], labelcolor=DELTA_TICK_COLOR, length=0, pad=1,
                       labelleft=first)
        if first:
            ax.set_ylabel("Time Reduction\nvs. PG (s)", fontsize=ROW_FONT["label"], labelpad=1)
        for side in ("top", "left", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.5)

        ax2 = ax.twinx()
        ax2.plot(x, data["join_smooth"], color="#3498db", linestyle="-", marker="o", markevery=WINDOW,
                 markersize=1.8, markerfacecolor="white", markeredgewidth=0.5, linewidth=0.9, alpha=0.95, zorder=4)
        ax2.set_ylim(0, join_max)
        ax2.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax3 = ax.twinx()
        ax3.plot(x, data["inter_smooth"], color="#e67e22", linestyle=(0, (5, 2.5)), marker="^", markevery=WINDOW,
                 markersize=1.9, markerfacecolor="white", markeredgewidth=0.5, linewidth=0.9, alpha=0.95, zorder=4)
        ax3.set_yscale("log")
        ax3.set_ylim(1e2, inter_max)
        for twin in (ax2, ax3):
            for side in ("top", "left", "right"):
                twin.spines[side].set_visible(False)
        if last:
            ax2.set_ylabel("# joins", fontsize=ROW_FONT["label"], color="#3498db", labelpad=1)
            ax2.tick_params(axis="y", labelcolor="#3498db", labelsize=ROW_FONT["tick"], length=0, pad=1)
            ax3.spines["right"].set_position(("outward", 16))
            ax3.set_ylabel("Inter. rows (log)", fontsize=ROW_FONT["label"], color="#e67e22", labelpad=1)
            ax3.tick_params(axis="y", which="both", labelcolor="#e67e22", labelsize=ROW_FONT["tick"], length=0, pad=1)
            ax3.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=4))
            ax3.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        else:
            for twin in (ax2, ax3):
                twin.tick_params(axis="y", which="both", right=False, labelright=False)
                twin.set_yticks([])
                twin.set_yticks([], minor=True)
    fig.text(0.5, 0.02 / fig_h, "Query Index", ha="center", va="bottom",
             fontsize=ROW_FONT["label"])
    row_handles = LEGEND_HANDLES[:2] + [
        Line2D([0], [0], color="#3498db", linestyle="-", marker="o", markerfacecolor="white", linewidth=1.0,
               markersize=2.6, label="# joins"),
        Line2D([0], [0], color="#e67e22", linestyle=(0, (5, 2.5)), marker="^", markerfacecolor="white",
               linewidth=1.0, markersize=2.8, label="Inter. rows"),
    ]
    fig.legend(handles=row_handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
               fontsize=ROW_FONT["legend"], columnspacing=1.5, handlelength=2.2, handletextpad=0.5,
               borderaxespad=0.0)
    out_path = OUT_DIR / "smrl_action_delta_onerow_tkde.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"Saved {out_path}")


GRID_W_IN = 3.45        # single column (IEEEtran \\columnwidth = 3.49 in)
GRID_LEFT_IN = 0.40
GRID_RIGHT_IN = 0.52
GRID_GAP_W_IN = 0.10
GRID_AX_H_IN = 0.58
GRID_TITLE_IN = 0.15
GRID_XTICK_IN = 0.13
GRID_GAP_H_IN = 0.06
GRID_TOP_IN = 0.24      # legend
GRID_BOTTOM_IN = 0.16   # "Query Index"


def main_two_by_two() -> None:
    """JOB, STACK, TPC-H, and STATS-CEB as a 2 x 2 single-column figure (same content as --one-row)."""
    panels = [collect_panel(w) for w in WORKLOADS] + [_stats_panel()]
    ymin = min(float(np.min(p["delta_min"])) for p in panels)
    ymax = max(float(np.max(p["delta_max"])) for p in panels)
    y_pad = max(0.05 * (ymax - ymin), 0.5)
    ymin, ymax = ymin - y_pad, ymax + y_pad
    join_max = np.ceil(max(float(np.max(p["join_smooth"])) for p in panels))
    inter_max = 10 ** np.ceil(np.log10(max(float(np.max(p["inter_smooth"])) for p in panels)))

    width = (GRID_W_IN - GRID_LEFT_IN - GRID_RIGHT_IN - GRID_GAP_W_IN) / 2
    row_h = GRID_TITLE_IN + GRID_AX_H_IN + GRID_XTICK_IN
    fig_h = GRID_TOP_IN + 2 * row_h + GRID_GAP_H_IN + GRID_BOTTOM_IN
    fig = plt.figure(figsize=(GRID_W_IN, fig_h))
    for idx, data in enumerate(panels):
        row, col = divmod(idx, 2)
        left = GRID_LEFT_IN + col * (width + GRID_GAP_W_IN)
        bottom = fig_h - GRID_TOP_IN - row * (row_h + GRID_GAP_H_IN) - GRID_TITLE_IN - GRID_AX_H_IN
        ax = fig.add_axes([left / GRID_W_IN, bottom / fig_h, width / GRID_W_IN, GRID_AX_H_IN / fig_h])
        first, last = col == 0, col == 1
        x = np.arange(len(data["qids"]))
        delta_s = data["delta_s"]
        ax.bar(x, delta_s, color=np.where(delta_s >= 0, "#2ecc71", "#e74c3c"), edgecolor="none",
               width=BAR_WIDTH, zorder=2)
        ax.errorbar(x, delta_s,
                    yerr=np.vstack([np.maximum(delta_s - data["delta_min"], 0.0),
                                    np.maximum(data["delta_max"] - delta_s, 0.0)]),
                    fmt="none", ecolor="black", elinewidth=0.4, capsize=0.6, capthick=0.4, zorder=3)
        ax.axhline(y=0, color="black", linewidth=0.5, zorder=3)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5, zorder=0)
        ax.set_xlim(-0.5, len(x) - 0.5)
        ax.set_ylim(ymin, ymax)
        ax.set_yticks([0, 10, 20, 30])
        if len(x) < 50:
            ax.set_xticks([0, 10, 20])
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        name = {"TPCH": "TPC-H"}.get(data["workload"], data["workload"])
        ax.set_title(name, fontsize=ROW_FONT["title"], pad=2,
                     color=TKDE_BLUE if name == "STATS-CEB" else "black")
        ax.tick_params(axis="x", labelsize=ROW_FONT["tick"], length=1.5, width=0.5, pad=1)
        ax.tick_params(axis="y", labelsize=ROW_FONT["tick"], labelcolor=DELTA_TICK_COLOR, length=0, pad=1,
                       labelleft=first)
        for side in ("top", "left", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.5)

        ax2 = ax.twinx()
        ax2.plot(x, data["join_smooth"], color="#3498db", linestyle="-", marker="o", markevery=WINDOW,
                 markersize=1.8, markerfacecolor="white", markeredgewidth=0.5, linewidth=0.9, alpha=0.95, zorder=4)
        ax2.set_ylim(0, join_max)
        ax2.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax3 = ax.twinx()
        ax3.plot(x, data["inter_smooth"], color="#e67e22", linestyle=(0, (5, 2.5)), marker="^", markevery=WINDOW,
                 markersize=1.9, markerfacecolor="white", markeredgewidth=0.5, linewidth=0.9, alpha=0.95, zorder=4)
        ax3.set_yscale("log")
        ax3.set_ylim(1e2, inter_max)
        for twin in (ax2, ax3):
            for side in ("top", "left", "right"):
                twin.spines[side].set_visible(False)
        if last:
            ax2.tick_params(axis="y", labelcolor="#3498db", labelsize=ROW_FONT["tick"], length=0, pad=1)
            ax3.spines["right"].set_position(("outward", 14))
            ax3.tick_params(axis="y", which="both", labelcolor="#e67e22", labelsize=ROW_FONT["tick"], length=0, pad=1)
            ax3.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=4))
            ax3.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        else:
            for twin in (ax2, ax3):
                twin.tick_params(axis="y", which="both", right=False, labelright=False)
                twin.set_yticks([])
                twin.set_yticks([], minor=True)
    mid = (GRID_BOTTOM_IN + GRID_XTICK_IN + (fig_h - GRID_TOP_IN - GRID_TITLE_IN)) / 2 / fig_h
    fig.text(0.02 / GRID_W_IN, mid, "Time Reduction vs. PG (s)", rotation=90, ha="left", va="center",
             fontsize=ROW_FONT["label"])
    # The right axes are identified by the legend and their tick colors.
    fig.text(0.5, 0.0, "Query Index", ha="center", va="bottom", fontsize=ROW_FONT["label"])
    row_handles = LEGEND_HANDLES[:2] + [
        Line2D([0], [0], color="#3498db", linestyle="-", marker="o", markerfacecolor="white", linewidth=1.0,
               markersize=2.6, label="# joins"),
        Line2D([0], [0], color="#e67e22", linestyle=(0, (5, 2.5)), marker="^", markerfacecolor="white",
               linewidth=1.0, markersize=2.8, label="Inter. rows"),
    ]
    fig.legend(handles=row_handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
               fontsize=ROW_FONT["legend"], columnspacing=1.0, handlelength=2.0, handletextpad=0.4,
               borderaxespad=0.0)
    out_path = OUT_DIR / "smrl_action_delta_2x2_tkde.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    import sys

    if "--two-by-two" in sys.argv:
        main_two_by_two()
    elif "--one-row" in sys.argv:
        main_one_row()
    elif "--stats-row" in sys.argv:
        main_stats_row()
    else:
        main()
# cd ./scripts/paper
# python3 plot_smrl_preworkloads_triptych.py
