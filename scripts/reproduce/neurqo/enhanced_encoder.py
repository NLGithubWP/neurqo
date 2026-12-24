#!/usr/bin/env python3
"""Compare two encoder implementations on identical released policy requests."""

from __future__ import annotations

import argparse
import math
import statistics
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import torch

from experience.store import ExperienceStore, canonical_trajectory, decode_payload
from optimization.actions import _semantic_action
from optimization.naming import ResultDictReader
from runtime.action_server import HierarchicalPolicyController
from scripts.reproduce.neurqo.enhanced_job import DECIDERS, write_json
from scripts.reproduce.neurqo.run import DATASETS, REPO
from model.policy.hierarchical_actor_critic import HACNetwork
from training.experience_trainer import load_model_checkpoint, save_checkpoint_atomic


def cases(store, rows):
    out = []
    for row in rows:
        payload = store.db.execute(
            "SELECT trajectory_encoding, trajectory_payload FROM replay_cache WHERE cache_id=?",
            (row["cache_id"],),
        ).fetchone()
        if payload is None:
            raise ValueError(f"missing released experience: {row['cache_id']}")
        out.append((Path(row["sql_path"]).stem, canonical_trajectory(decode_payload(*payload))))
    return out


def compare(base, batched, requests, repetitions):
    controllers = (base, batched)
    timings = defaultdict(lambda: [[], []])
    for repetition in range(repetitions):
        for controller in controllers:
            # Retain normal inter-request cache reuse within each benchmark pass.
            for name in ("_query_graph_cache", "_plan_tree_cache", "_encoded_state_cache",
                         "_shared_embedding_cache"):
                getattr(controller, name).clear()
        for number, (query_id, trajectory) in enumerate(requests):
            for item in trajectory:
                state = item["state"]
                phase = item["phase"]
                responses = {}
                first = (number + repetition) % 2
                for index in (first, 1 - first):
                    started = perf_counter_ns()
                    responses[index] = controllers[index].predict(state)
                    timings[phase][index].append((perf_counter_ns() - started) / 1e6)
                actions = [
                    _semantic_action(phase, DECIDERS[phase](state, responses[index]))
                    for index in (0, 1)
                ]
                if actions[0] != actions[1]:
                    raise AssertionError(f"{query_id}/{phase}: action changed: {actions}")
                for key in ("predicted_value", "action_probability"):
                    if key in responses[0] and not math.isclose(
                        responses[0][key], responses[1][key], abs_tol=1e-5, rel_tol=1e-5,
                    ):
                        raise AssertionError(f"{query_id}/{phase}: {key} changed")
    return dict(timings)


def summarize(timings, repetitions):
    output = {}
    for phase, (before, after) in sorted(timings.items()):
        output[phase] = {
            "requests": len(before) // repetitions,
            "baseline_total_ms": sum(before) / repetitions,
            "enhanced_total_ms": sum(after) / repetitions,
            "baseline_median_ms": statistics.median(before),
            "enhanced_median_ms": statistics.median(after),
            "speedup": sum(before) / sum(after),
        }
    return output


def run(args):
    spec = DATASETS[args.dataset]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    with args.reference.open(newline="") as handle:
        for row in ResultDictReader(handle):
            if row["dataset"] == spec.name and row["method"] == "NeurQO":
                if row["protocol"] in args.protocols:
                    grouped[row["protocol"], row["fold"]].append(row)
    if not grouped:
        raise ValueError("no released results for requested protocols")
    metrics = defaultdict(lambda: defaultdict(lambda: [[], []]))
    folds = {}
    with ExperienceStore(spec.cache, read_only=True) as store:
        for (protocol, fold), rows in sorted(grouped.items()):
            checkpoints = {REPO / row["checkpoint"] for row in rows}
            if len(checkpoints) != 1:
                raise ValueError(f"{protocol}/{fold}: expected one released checkpoint")
            original = checkpoints.pop()
            folder = args.output / protocol / fold
            folder.mkdir(parents=True, exist_ok=True)
            enhanced = folder / f"enhanced_{args.variant}.pt"
            model, metadata, _ = load_model_checkpoint(original, hidden=128, device=torch.device("cpu"))
            metadata["enhanced_variant"] = args.variant
            # Added modules (if any) keep their zero-initialized residual outputs.
            wrapped = HACNetwork(128, enhanced_variant=args.variant)
            incompatible = wrapped.load_state_dict(model.state_dict(), strict=False)
            if incompatible.unexpected_keys:
                raise RuntimeError(f"unexpected keys: {incompatible.unexpected_keys}")
            save_checkpoint_atomic(enhanced, {"model_state": wrapped.state_dict(), "metadata": metadata})
            base, batched = (
                HierarchicalPolicyController(
                    model_path=str(path), catalog_path=str(args.catalog),
                    workload=args.dataset, device="cpu", torch_threads=1,
                ) for path in (original, enhanced)
            )
            requests = cases(store, rows)
            timings = compare(base, batched, requests, args.repetitions)
            folds[f"{protocol}/{fold}"] = summarize(timings, args.repetitions)
            for phase, (before, after) in timings.items():
                for stages in (metrics[protocol], metrics["all"]):
                    for stage in (phase, "total"):
                        stages[stage][0].extend(before)
                        stages[stage][1].extend(after)
            print(f"{spec.name}/{protocol}/{fold}: {len(requests)} trajectories, "
                  f"{sum(len(items) for _, items in requests)} requests unchanged", flush=True)
    report = {
        "dataset": spec.name,
        "torch_version": torch.__version__,
        "repetitions": args.repetitions,
        "folds": folds,
        "protocols": {key: summarize(timings, args.repetitions) for key, timings in metrics.items()},
    }
    write_json(args.output / "enhanced_encoder_timings.json", report)
    print(report["protocols"]["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REPO / "results/benchmark/nqo/nqo_runs.csv")
    parser.add_argument("--protocols", nargs="+")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--variant", default="batched_encoder")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    supported = DATASETS[args.dataset].protocols
    args.protocols = args.protocols or supported
    if set(args.protocols) - set(supported):
        parser.error(f"{args.dataset} supports only {supported}")
    if not args.output.name.startswith("enhanced_"):
        parser.error("--output must be an enhanced_* directory")
    run(args)
