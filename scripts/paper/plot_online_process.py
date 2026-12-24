#!/usr/bin/env python3
"""TKDE Task 2: online retraining over the query stream (5-action simulator, seeds 42-44).

Per workload, two stacked panels sharing the x axis (queries processed):
  top    = cumulative WS so far (higher is better; the end point is the table value),
  bottom = cumulative online-learning overhead (lower is better; one step = one retrain).
Per-window execution and overhead are averaged over the three seeds before accumulating.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.lines import Line2D

from common import FONT_CFG


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "scripts" / "paper" / "figs"
DATA = ROOT / "results" / "benchmark" / "tkde" / "online" / "enhanced_online_sim_final.json"
WORKLOADS = {"stack2": "STACK", "job": "JOB", "stats": "STATS"}
METHODS = ["Ours", "ShiftHandler", "fifo", "reservoir", "keep_all", "frozen"]
LABEL = {"Ours": "NeurQO", "ShiftHandler": "ShiftHandler", "fifo": "FIFO", "reservoir": "Reservoir",
         "keep_all": "Keep-All", "frozen": "Frozen"}
COLOR = {"Ours": "#e36a00", "ShiftHandler": "#1f77b4", "fifo": "#12a777", "reservoir": "#9467bd",
         "keep_all": "#d62728", "frozen": "#7f7f7f"}
STYLE = {"Ours": "-", "ShiftHandler": "--", "fifo": "-.", "reservoir": (0, (3, 1, 1, 1, 1, 1)),
         "keep_all": ":", "frozen": (0, (5, 2))}
LINE_WIDTH = {m: 2.2 for m in METHODS} | {"Ours": 3.6}
BASELINE_WIDTH = 2.0
FIGSIZE = (3.3, 4.1)
OVERHEAD_YMAX = 240.0
PLOT_FONT = {
    "base": FONT_CFG["base"] + 1,
    "label": FONT_CFG["label"] + 2,
    "title": FONT_CFG["title"] + 1,
    "legend": FONT_CFG["legend"] + 0.3,
    "xtick": FONT_CFG["xtick"] + 2.5,
    "ytick": FONT_CFG["ytick"] + 2.5,
}


def _series(runs: dict[str, list[dict]]) -> dict[str, np.ndarray]:
    seeds = list(runs.values())
    n = len(seeds[0])
    mean = lambda f: np.array([np.mean([f(s[k]) for s in seeds]) for k in range(n)])  # noqa: E731
    return {
        "exec_s": mean(lambda r: r["learned_ms"]) / 1000.0,
        "overhead_s": mean(lambda r: r["retrain_s"] + r["diagnose_s"] + r["buffer_s"]),
        "pg_s": np.array([r["pg_ms"] for r in seeds[0]]) / 1000.0,
        "queries": np.cumsum([r["queries"] for r in seeds[0]]),
        "phase": [r["phase"] for r in seeds[0]],
    }


def _phases(series: dict) -> list[tuple[float, float, str]]:
    q, phase = series["queries"], series["phase"]
    spans, start = [], 0.0
    for k in range(len(phase)):
        last = k == len(phase) - 1
        if last or phase[k + 1].split(":")[0] != phase[k].split(":")[0]:
            name = phase[k].split(":")[1]
            spans.append((start, float(q[k]), "Mix" if name == "mixed" else name))
            start = float(q[k])
    return spans


def _style(ax) -> None:
    ax.grid(axis="y", color="#dddddd", linewidth=1.2)
    ax.grid(axis="x", visible=False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(2.8)
    ax.tick_params(axis="x", length=0, labelsize=PLOT_FONT["xtick"], pad=6)
    ax.tick_params(axis="y", which="both", length=0, labelsize=PLOT_FONT["ytick"])


def _plot_workload(key: str, runs: dict[str, dict], preview: Path | None) -> Path:
    plt.rcParams.update({"font.size": PLOT_FONT["base"], "axes.labelsize": PLOT_FONT["label"],
                         "axes.titlesize": PLOT_FONT["title"]})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=FIGSIZE, sharex=True, constrained_layout=True,
                                      gridspec_kw={"height_ratios": [1.5, 1.0]})
    series = {m: _series(runs[m]) for m in METHODS}
    q = series["Ours"]["queries"]
    spans = _phases(series["Ours"])
    for _, end, _ in spans[:-1]:
        for ax in (top, bottom):
            ax.axvline(end, color="#c8c8c8", lw=1.0, zorder=0)
    top.axhline(1.0, color="#8a8a8a", lw=BASELINE_WIDTH, zorder=1)
    for m in reversed(METHODS):   # Ours last, on top
        s = series[m]
        z = 5 if m == "Ours" else 3
        top.plot(s["queries"], np.cumsum(s["pg_s"]) / np.cumsum(s["exec_s"]), color=COLOR[m],
                 ls=STYLE[m], lw=LINE_WIDTH[m], zorder=z)
        if m == "frozen":
            continue
        # retraining after window k happens once its queries have run
        bottom.step(np.concatenate([[0.0], s["queries"]]), np.concatenate([[0.0], np.cumsum(s["overhead_s"])]),
                    where="post", color=COLOR[m], ls=STYLE[m], lw=LINE_WIDTH[m], zorder=z)
    # Keep-All leaves the panel: label its total at the top right, arrow to where it exits
    keep_all = np.cumsum(series["keep_all"]["overhead_s"])
    exit_x = float(series["keep_all"]["queries"][int(np.argmax(keep_all > OVERHEAD_YMAX))])
    bottom.annotate(f"{LABEL['keep_all']}: {keep_all[-1]:.0f}s", xy=(exit_x, OVERHEAD_YMAX * 0.97),
                    xytext=(q[-1] * 0.99, OVERHEAD_YMAX * 0.92), ha="right", va="center",
                    fontsize=PLOT_FONT["base"] - 2, color=COLOR["keep_all"],
                    arrowprops=dict(arrowstyle="->", color=COLOR["keep_all"], lw=1))
    # phase names on a secondary top axis, title above them
    phase_axis = top.secondary_xaxis("top")
    phase_axis.set_xticks([(a + b) / 2 for a, b, _ in spans], [name for _, _, name in spans])
    phase_axis.tick_params(length=0, labelsize=PLOT_FONT["xtick"] - 2, labelcolor="#666666", pad=1)
    phase_axis.spines["top"].set_visible(False)
    top.set_title(WORKLOADS[key], pad=4)
    top.set_ylabel("Cumulative WS")
    bottom.set_ylabel("Overhead (s)")
    fig.align_ylabels([top, bottom])
    bottom.set_xlabel("Queries Processed")
    bottom.set_ylim(0.0, OVERHEAD_YMAX)
    bottom.set_yticks([0, 100, 200])
    top.set_xlim(0.0, float(q[-1]))
    _style(top)
    _style(bottom)
    output = OUT_DIR / f"online_process_{WORKLOADS[key].lower()}.pdf"
    fig.savefig(output, bbox_inches="tight")
    if preview is not None:
        fig.savefig(preview / output.with_suffix(".png").name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output


def _save_shared_legend(preview: Path | None) -> Path:
    handles = [Line2D([0], [0], color=COLOR[m], ls=STYLE[m], lw=LINE_WIDTH[m]) for m in METHODS]
    handles.append(Line2D([0], [0], color="#8a8a8a", lw=BASELINE_WIDTH))
    labels = [LABEL[m] for m in METHODS] + ["PostgreSQL"]
    fig = plt.figure(figsize=(7.6, 0.45))
    fig.legend(handles, labels, frameon=False, loc="center", ncol=len(labels), handlelength=2.6,
               handletextpad=0.5, columnspacing=1.3, fontsize=PLOT_FONT["legend"] + 1)
    output = OUT_DIR / "online_process_legend.pdf"
    fig.savefig(output, bbox_inches="tight", pad_inches=0.01, transparent=True)
    if preview is not None:
        fig.savefig(preview / output.with_suffix(".png").name, dpi=150, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    return output


ONECOL_WIDTH = 3.45          # IEEEtran \columnwidth is 252 pt (3.49 in); include at \columnwidth
ONECOL_HEIGHT = 2.02          # panels about 22% flatter than the 2.35 in version
ONECOL_ORDER = ["job", "stack2", "stats"]
ONECOL_FONT = {"tick": 7, "label": 8, "title": 8, "phase": 6, "legend": 7, "annot": 6}
ONECOL_LW = {m: 1.0 for m in METHODS} | {"Ours": 1.8}


def _style_small(ax) -> None:
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.grid(axis="x", visible=False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="x", length=0, labelsize=ONECOL_FONT["tick"], pad=2)
    ax.tick_params(axis="y", which="both", length=0, labelsize=ONECOL_FONT["tick"], pad=1)


def _plot_one_column(data: dict, preview: Path | None) -> Path:
    """All three streams in one single-column figure (rows: WS / overhead; columns: workloads)."""
    plt.rcParams.update({"font.size": ONECOL_FONT["tick"], "axes.labelsize": ONECOL_FONT["label"],
                         "axes.titlesize": ONECOL_FONT["title"]})
    fig, axes = plt.subplots(2, 3, figsize=(ONECOL_WIDTH, ONECOL_HEIGHT), sharex="col", layout="constrained",
                             gridspec_kw={"height_ratios": [1.08, 1.0]})
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.06, hspace=0.02)
    for j, key in enumerate(ONECOL_ORDER):
        top, bottom = axes[0, j], axes[1, j]
        runs = data[key]
        series = {m: _series(runs[m]) for m in METHODS}
        q = series["Ours"]["queries"]
        spans = _phases(series["Ours"])
        for _, end, _ in spans[:-1]:
            for ax in (top, bottom):
                ax.axvline(end, color="#c8c8c8", lw=0.6, zorder=0)
        top.axhline(1.0, color="#8a8a8a", lw=1.0, zorder=1)
        for m in reversed(METHODS):
            s = series[m]
            z = 5 if m == "Ours" else 3
            top.plot(s["queries"], np.cumsum(s["pg_s"]) / np.cumsum(s["exec_s"]), color=COLOR[m],
                     ls=STYLE[m], lw=ONECOL_LW[m], zorder=z)
            if m == "frozen":
                continue
            bottom.step(np.concatenate([[0.0], s["queries"]]), np.concatenate([[0.0], np.cumsum(s["overhead_s"])]),
                        where="post", color=COLOR[m], ls=STYLE[m], lw=ONECOL_LW[m], zorder=z)
        keep_all = np.cumsum(series["keep_all"]["overhead_s"])
        exit_x = float(series["keep_all"]["queries"][int(np.argmax(keep_all > OVERHEAD_YMAX))])
        bottom.annotate(f"{keep_all[-1]:.0f}s", xy=(exit_x, OVERHEAD_YMAX * 0.97),
                        xytext=(q[-1] * 0.98, OVERHEAD_YMAX * 0.86), ha="right", va="center",
                        fontsize=ONECOL_FONT["annot"], color=COLOR["keep_all"],
                        arrowprops=dict(arrowstyle="->", color=COLOR["keep_all"], lw=0.6))
        phase_axis = top.secondary_xaxis("top")
        phase_axis.set_xticks([(a + b) / 2 for a, b, _ in spans], [name for _, _, name in spans])
        phase_axis.tick_params(length=0, labelsize=ONECOL_FONT["phase"], labelcolor="#666666", pad=0.5)
        phase_axis.spines["top"].set_visible(False)
        top.set_title(WORKLOADS[key], pad=2, fontsize=ONECOL_FONT["title"])
        top.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        top.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
        bottom.set_ylim(0.0, OVERHEAD_YMAX)
        bottom.set_yticks([0, 100, 200])
        if j > 0:
            bottom.tick_params(axis="y", labelleft=False)
        top.set_xlim(0.0, float(q[-1]))
        bottom.set_xticks([0, 300, 600, 900])
        _style_small(top)
        _style_small(bottom)
    axes[0, 0].set_ylabel("Cum. WS", labelpad=2, fontsize=ONECOL_FONT["label"] - 0.5)
    axes[1, 0].set_ylabel("Ovh. (s)", labelpad=2, fontsize=ONECOL_FONT["label"] - 0.5)
    fig.align_ylabels(axes[:, 0])
    fig.supxlabel("Queries Processed", fontsize=ONECOL_FONT["label"])
    handles = [Line2D([0], [0], color=COLOR[m], ls=STYLE[m], lw=ONECOL_LW[m]) for m in METHODS]
    handles.append(Line2D([0], [0], color="#8a8a8a", lw=1.0))
    labels = [LABEL[m] for m in METHODS] + ["PostgreSQL"]
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False, handlelength=2.2,
               handletextpad=0.4, columnspacing=0.9, fontsize=ONECOL_FONT["legend"], borderaxespad=0.1)
    output = OUT_DIR / "online_process_onecol.pdf"
    fig.savefig(output, bbox_inches="tight", pad_inches=0.01)
    if preview is not None:
        fig.savefig(preview / output.with_suffix(".png").name, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--preview", type=Path, help="also write PNG previews to this directory")
    parser.add_argument("--one-column", action="store_true",
                        help="write only the single-column figure online_process_onecol.pdf")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.data.read_text())["workloads"]
    if args.one_column:
        print(_plot_one_column(data, args.preview))
        return
    for key in WORKLOADS:
        print(_plot_workload(key, data[key], args.preview))
    print(_save_shared_legend(args.preview))


if __name__ == "__main__":
    main()
