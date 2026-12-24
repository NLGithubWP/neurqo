#!/usr/bin/env python3
"""Isolated TKDE exploration training on the development container.

Wraps ``benchmarking.dataset_training`` (PG reference, independent actions,
pretrain, online training, test-fold checkpoint selection) like
``docker_train.py``, but

* runs on the development container ``neurdb_dev_opt`` with a workspace under
  ``/tmp/enhanced_explore_train``,
* always uses an explicit, run-family-specific ``enhanced_*`` experience
  database (never the shared default buffer),
* can start from an initial checkpoint (e.g. an enhanced-variant
  initialization) and reuse the PG/action collection of an earlier run.

Outputs go to a host directory whose path must contain an ``enhanced_*``
component.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/reproduce"))

from docker_train import copy_from, ensure_pglast, run_worker, stage_source, validate_dataset  # noqa: E402

CONTAINER = "neurdb_dev_opt"
BASE = "/tmp/enhanced_explore_train"


def docker(*args, user="neurdb", check=True):
    return subprocess.run(
        ["docker", "exec", "-u", user, CONTAINER, *map(str, args)], check=check
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--name", required=True, help="enhanced_* run name")
    parser.add_argument("--experience-db", required=True, help="enhanced_*.sqlite in container")
    parser.add_argument("--protocol", default="random")
    parser.add_argument("--fold", default="all")
    parser.add_argument("--pretrain-epochs", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--ai-port", type=int, default=18140)
    parser.add_argument("--action-config", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path, help="host checkpoint")
    parser.add_argument("--reuse-collection", help="container workspace of an earlier run")
    parser.add_argument(
        "--seed-experience-db",
        help="container buffer (e.g. a collection-only snapshot) copied into "
        "--experience-db before training; the run then trains only on its own "
        "experience plus this snapshot",
    )
    parser.add_argument(
        "--online-freeze-shared-encoder",
        action="store_true",
        help="online iterations keep the bootstrap's shared query-graph encoder fixed",
    )
    parser.add_argument(
        "--seed", type=int,
        help="trainer/sampling seed (default: the pipeline's 42); an enhanced "
        "--initial-checkpoint must be built with the same seed",
    )
    parser.add_argument(
        "--replay-action-cost-temperature", type=float,
        help="replay targets from measured relative regret (soft, not class-balanced); "
        "passed to every trainer call (bootstrap and online)",
    )
    parser.add_argument(
        "--replay-cost-sensitive", action="store_true",
        help="weight Dec/Sched replay targets by the runtime at stake (no class balancing)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    validate_dataset(args.dataset)
    for value in (args.name, Path(args.experience_db).name):
        if not value.startswith("enhanced_"):
            parser.error("run name and experience db must start with enhanced_")
    if not any(part.startswith("enhanced_") for part in args.output.parts):
        parser.error("output path must contain an enhanced_* component")
    if args.output.exists():
        parser.error(f"output exists: {args.output}")
    run_id = uuid.uuid4().hex
    workspace = f"{BASE}/{args.dataset}/{args.name}_{run_id[:8]}"
    request = {
        "operation": "train",
        "container": CONTAINER,
        "dataset": args.dataset,
        "workspace": workspace,
        "run_id": run_id,
        "experience_db": args.experience_db,
        "replay_group": f"{args.dataset}:{args.name}:fixed",
        "protocol": args.protocol,
        "fold": args.fold,
        "pretrain_epochs": args.pretrain_epochs,
        "iterations": args.iterations,
        "eval_every": args.eval_every,
        "ai_port": args.ai_port,
        "action_config": json.loads(args.action_config.read_text()),
    }
    if args.reuse_collection:
        request["reuse_collection"] = args.reuse_collection
        previous = json.loads(
            subprocess.run(
                ["docker", "exec", CONTAINER, "cat", f"{args.reuse_collection}/run.json"],
                check=True, capture_output=True, text=True,
            ).stdout
        )
        # Reused reports must come with their collection records: either the
        # same buffer or a private copy of its collection snapshot.
        request["replay_group"] = previous["replay_group"]
        if previous["experience_db"] != args.experience_db and not args.seed_experience_db:
            parser.error("reuse requires the same experience db or --seed-experience-db")
    if args.seed_experience_db:
        exists = subprocess.run(
            ["docker", "exec", CONTAINER, "test", "-e", args.experience_db]
        ).returncode == 0
        if exists:
            parser.error(f"experience db already exists: {args.experience_db}")
        docker("cp", args.seed_experience_db, args.experience_db)
        docker("chmod", "u+w", args.experience_db)
        request["seed_experience_db"] = args.seed_experience_db
    args.output.mkdir(parents=True)
    stage_source(CONTAINER, workspace)
    ensure_pglast(CONTAINER)
    if args.initial_checkpoint:
        target = f"{workspace}/initial.pt"
        subprocess.run(
            ["docker", "cp", str(args.initial_checkpoint), f"{CONTAINER}:{target}"],
            check=True,
        )
        docker("chown", "neurdb", target, user="root")
        request["initial_checkpoint"] = target
    if args.online_freeze_shared_encoder:
        request["online_freeze_shared_encoder"] = True
    if args.seed is not None:
        request["seed"] = args.seed
    if args.replay_action_cost_temperature:
        request["replay_action_cost_temperature"] = args.replay_action_cost_temperature
    if args.replay_cost_sensitive:
        request["replay_cost_sensitive"] = True
    payload = json.dumps(request, indent=2) + "\n"
    (args.output / "run.json").write_text(payload)
    subprocess.run(
        ["docker", "exec", "-i", "-u", "neurdb", CONTAINER, "tee", f"{workspace}/run.json"],
        input=payload, text=True, check=True, stdout=subprocess.DEVNULL,
    )
    code = run_worker(CONTAINER, request, args.output)
    for name in ("deployment.json", "catalog.json", "compatibility.json"):
        subprocess.run(
            ["docker", "cp", f"{CONTAINER}:{workspace}/{name}", str(args.output / name)],
            check=False,
        )
    for name in ("models", "reports"):
        (args.output / name).mkdir(exist_ok=True)
        subprocess.run(
            ["docker", "cp", f"{CONTAINER}:{workspace}/{name}/.", str(args.output / name)],
            check=False,
        )
    print(f"Saved: {args.output.resolve()}\nContainer workspace: {workspace}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
