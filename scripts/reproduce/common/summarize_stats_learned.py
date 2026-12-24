#!/usr/bin/env python3
"""Main-table cells for the learned baselines on STATS-CEB (TKDE extension).

Reads each baseline's STATS outputs under results/benchmark/tkde/stats_baselines
and applies exactly the main-table rules from results/benchmark/build_overall_performance_comparison.py
(first-run PG from the baselines' own postgres.csv, execution capped at min(5 x PG, 360 s),
PG fallback / PG-default selections charged at PG time, WS / GS / improved count).

Cells are reported per protocol with and without inference time. A method whose outputs are
missing or incomplete is reported as such instead of being summarized on partial data.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from benchmarking.workloads import SPLIT_PROTOCOLS, split_folds  # noqa: E402

WORKLOAD = "STATS"
STATS_DIR = ROOT / "results" / "benchmark" / "tkde" / "stats_baselines"
PROTOCOLS = ("base_query", "leave_one_out", "random")
METHODS = ("FASTgres", "TONIC", "GenJoin", "HybridQO", "AutoSteer")


def load_builder():
    path = ROOT / "results" / "benchmark" / "build_overall_performance_comparison.py"
    spec = importlib.util.spec_from_file_location("overall_builder", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up
    spec.loader.exec_module(module)
    return module


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def protocol_of(fold: str) -> str:
    return fold.rsplit("_", 1)[0]


def expected_keys(protocol: str) -> set[tuple[str, str]]:
    return {(fold, q) for fold, spec in split_folds(WORKLOAD, protocol).items() for q in spec["test"]}


def inference_map(method_dir: str) -> dict | None:
    path = STATS_DIR / "inference" / method_dir / "stats.csv"
    if not path.is_file():
        return None
    return {(r["protocol"], r["fold"], r["query_id"]): float(r["inference_s"]) for r in read_csv(path)}


def record(pg: float, execution: float, inference: float | None, fallback=False, pg_default=False) -> dict:
    return {
        "postgres_first_s": pg,
        "execution_first_s": execution,
        "inference_s": 0.0 if inference is None else inference,
        "has_inference": inference is not None,
        "used_postgres_fallback": str(bool(fallback)),
        "selected_postgres_default": str(bool(pg_default)),
    }


def tonic_or_fastgres(method_dir: str, pg: dict) -> dict:
    inference = inference_map(method_dir)
    out = {}
    for protocol in PROTOCOLS:
        path = STATS_DIR / method_dir / f"{protocol}_results.csv"
        if not path.is_file():
            continue
        out[protocol] = {
            (r["fold"], r["query_id"]): record(
                pg[r["query_id"]],
                float(r["run1_charged_s"]),
                None if inference is None else inference.get((protocol, r["fold"], r["query_id"])),
            )
            for r in read_csv(path)
        }
    return out


def autosteer(pg: dict) -> dict:
    out = {}
    for protocol in PROTOCOLS:
        path = STATS_DIR / "autosteer" / f"{protocol}_results.csv"
        if not path.is_file():
            continue
        out[protocol] = {
            (r["fold"], r["query_id"]): record(
                pg[r["query_id"]],
                float(r["run1_charged_s"]),
                float(r["inference_s"]),
                pg_default=r["disabled_rules"] in ("", "None"),
            )
            for r in read_csv(path)
        }
    return out


def hybridqo(pg: dict) -> dict:
    out: dict = {}
    for protocol in PROTOCOLS:
        for fold in split_folds(WORKLOAD, protocol):
            path = STATS_DIR / "hybridqo" / f"{fold}_results.csv"
            if not path.is_file():
                continue
            for r in read_csv(path):
                out.setdefault(protocol, {})[(fold, r["query_id"])] = record(
                    pg[r["query_id"]],
                    float(r["execution_runtime_s"]),
                    float(r["inference_s"] or 0.0),
                    fallback=r["used_fallback"].strip().lower() == "true",
                )
    return out


def genjoin(pg: dict) -> dict:
    path = STATS_DIR / "genjoin" / "random_model_results.csv"
    out: dict = {}
    if not path.is_file():
        return out
    for r in read_csv(path):
        if int(r["run_id"]) != 0:
            continue
        charged = float(r["charged_db_s"])
        out.setdefault(protocol_of(r["fold"]), {})[(r["fold"], r["query_id"])] = record(
            pg[r["query_id"]],
            charged,
            max(0.0, float(r["method_runtime_s"]) - charged),
            fallback=r["used_fallback"].strip().lower() == "true",
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=STATS_DIR / "learned_main_table_cells.csv")
    args = parser.parse_args()

    builder = load_builder()
    pg = {r["query_id"]: float(r["run1_charged_s"]) for r in read_csv(STATS_DIR / "postgres.csv")}
    assert tuple(SPLIT_PROTOCOLS[WORKLOAD]) == PROTOCOLS
    sources = {
        "FASTgres": tonic_or_fastgres("fastgres", pg),
        "TONIC": tonic_or_fastgres("tonic", pg),
        "GenJoin": genjoin(pg),
        "HybridQO": hybridqo(pg),
        "AutoSteer": autosteer(pg),
    }
    rows = []
    print(f"PG reference: {len(pg)} queries, {sum(pg.values()):.1f} s (baselines' own postgres.csv run 1)")
    for method in METHODS:
        for without_inference in (False, True):
            label = method + (" (w/o inference)" if without_inference else "")
            cells = {}
            for protocol in PROTOCOLS:
                have = sources[method].get(protocol, {})
                want = expected_keys(protocol)
                if set(have) != want:
                    cells[protocol] = f"pending ({len(set(have) & want)}/{len(want)})"
                    continue
                recs = [have[key] for key in sorted(want)]
                if not without_inference and not all(r["has_inference"] for r in recs):
                    cells[protocol] = "pending (inference not measured)"
                    continue
                triples = [builder.normalized_learned_record(method, WORKLOAD, r) for r in recs]
                pairs = [
                    (p, max(0.000001, e + (0.0 if without_inference else i)))
                    for p, e, i in triples
                ]
                cells[protocol] = builder.format_summary(builder.summarize(pairs))
            rows.append({"method": label, **{f"STATS {p}": cells[p] for p in PROTOCOLS}})
            print(f"{label:28s} | " + " | ".join(cells[p] for p in PROTOCOLS))
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
