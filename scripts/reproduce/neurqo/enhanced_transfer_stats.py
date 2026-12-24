#!/usr/bin/env python3
"""Zero-shot cross-workload transfer between STATS-CEB and JOB / STACK / TPC-H (TKDE Figure 6).

Same protocol as the existing Figure 6 directions: random
split, the source policy of fold k (its best checkpoint) is applied without retraining or
fine-tuning to the target's random-split test queries of fold k, and the three folds together cover
the target workload.

Sources
* STATS (original NeurQO): formal-best checkpoints of enhanced_stats_base_r{a,b,c}p200i16, i.e. the
  policies behind the STATS "NeurQO" main-table row.
* JOB / STACK / TPC-H: the released checkpoints results/models/<w>/random/<fold>/best.pt, the same
  "source-best" checkpoints the existing directions use.

Each direction runs the container pipeline's ``benchmark`` operation (benchmarking.dataset_training)
in a fresh workspace that carries the TARGET's action configuration, catalog, compatibility manifest
and PostgreSQL reference, with a private, initially empty enhanced_* experience database.
Directions must run sequentially (one database client at a time).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/reproduce"))

from docker_train import ensure_pglast, run_worker, stage_source  # noqa: E402

CONTAINER = "neurdb_dev_opt"
BASE = "/tmp/enhanced_explore_train/transfer"  # symlink to /code/neurdb-dev/.exp_tkde/transfer (/home)
EXPERIENCE = "/tmp/enhanced_explore_train/experience"
TRAIN = ROOT / "results" / "training" / "enhanced_workload_explore" / "train"
OUT = ROOT / "results" / "training" / "enhanced_workload_explore" / "transfer"
DATABASES = {"job": "imdb_ori", "stack": "so", "tpch": "tpch", "stats": "enhanced_stats"}
# Target templates: container workspaces of the formal TKDE runs (JOB / STACK / TPC-H) and the host
# copy of the STATS base run (its container workspace no longer exists).
TEMPLATES = {
    "job": "/tmp/enhanced_explore_train/job/enhanced_job_batchedcs_rap200i16_7a5f8525",
    "stack": "/tmp/enhanced_explore_train/stack/enhanced_stack_batchedcs_rap200i16_4aa80898",
    "tpch": "/tmp/enhanced_explore_train/tpch/enhanced_tpch_batchedcs_rap200i16_43a46544",
}
STATS_HOST = TRAIN / "enhanced_stats_base_rap200i16"
STATS_PG = TRAIN / "enhanced_stats_base_ra" / "reports" / "stats" / "postgres"


def docker(*args, user="neurdb", check=True, **kw):
    return subprocess.run(["docker", "exec", "-u", user, CONTAINER, *map(str, args)], check=check, **kw)


def put(host: Path, target: str) -> None:
    subprocess.run(["docker", "cp", str(host), f"{CONTAINER}:{target}"], check=True)
    docker("chown", "neurdb", target, user="root")


def source_checkpoint(source: str, fold: str) -> Path:
    if source == "stats":
        return TRAIN / f"enhanced_stats_base_r{fold}p200i16" / "models" / "random" / fold / "best.pt"
    return ROOT / "results" / "models" / source / "random" / fold / "best.pt"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=DATABASES)
    parser.add_argument("--target", required=True, choices=DATABASES)
    parser.add_argument("--fold", default="all", choices=("all", "a", "b", "c"))
    parser.add_argument("--query", action="append", help="restrict to these test queries (smoke test)")
    parser.add_argument("--tag", default="", help="suffix of the run name, e.g. _smoke")
    parser.add_argument("--ai-port", type=int, default=18140)
    args = parser.parse_args(argv)
    if args.source == args.target or "stats" not in (args.source, args.target):
        parser.error("only the new STATS directions are run here")
    name = f"enhanced_transfer_{args.source}2{args.target}{args.tag}"
    output = OUT / name
    if output.exists():
        parser.error(f"output exists: {output}")
    run_id = uuid.uuid4().hex
    workspace = f"{BASE}/{name}_{run_id[:8]}"
    experience_db = f"{EXPERIENCE}/{name}.sqlite"
    if docker("test", "-e", experience_db, check=False).returncode == 0:
        parser.error(f"experience db exists: {experience_db}")

    # Target deployment template.
    if args.target == "stats":
        template = json.loads((STATS_HOST / "deployment.json").read_text())
        files = {"catalog.json": STATS_HOST / "catalog.json",
                 "compatibility.json": STATS_HOST / "compatibility.json"}
    else:
        template = json.loads(docker("cat", f"{TEMPLATES[args.target]}/deployment.json",
                                     capture_output=True, text=True).stdout)
        files = {}
    output.mkdir(parents=True)
    stage_source(CONTAINER, workspace)
    ensure_pglast(CONTAINER)
    docker("mkdir", "-p", f"{workspace}/models", f"{workspace}/reports/{args.target}/postgres")
    if args.target == "stats":
        for name_, path in files.items():
            put(path, f"{workspace}/{name_}")
        for item in ("baseline.json", "episodes.csv"):
            put(STATS_PG / item, f"{workspace}/reports/stats/postgres/{item}")
    else:
        src = TEMPLATES[args.target]
        for item in ("catalog.json", "compatibility.json"):
            docker("cp", f"{src}/{item}", f"{workspace}/{item}")
        for item in ("baseline.json", "episodes.csv"):
            docker("cp", f"{src}/reports/{args.target}/postgres/{item}",
                   f"{workspace}/reports/{args.target}/postgres/{item}")
    action_config = template["action_config"]
    payload = json.dumps(action_config, indent=2) + "\n"
    subprocess.run(["docker", "exec", "-i", "-u", "neurdb", CONTAINER, "tee", f"{workspace}/action-config.json"],
                   input=payload, text=True, check=True, stdout=subprocess.DEVNULL)

    models, sources = {}, {}
    for fold in "abc":
        checkpoint = source_checkpoint(args.source, fold)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        target = f"{workspace}/models/{args.source}_random_{fold}.pt"
        put(checkpoint, target)
        models[f"random/{fold}"] = target
        sources[fold] = str(checkpoint.relative_to(ROOT))

    deployment = {
        **{k: v for k, v in template.items() if k not in ("models",)},
        "workspace": workspace,
        "run_id": run_id,
        "dataset": args.target,
        "database": DATABASES[args.target],
        "baseline": f"{workspace}/reports/{args.target}/postgres/baseline.json",
        "experience_db": experience_db,
        "replay_group": f"{args.target}:{name}:fixed",
        "ai_port": args.ai_port,
        "models": models,
    }
    for key in ("database", "dataset"):
        if template.get(key) not in (None, deployment[key]):
            raise RuntimeError(f"template {key} mismatch: {template.get(key)}")
    text = json.dumps(deployment, indent=2) + "\n"
    subprocess.run(["docker", "exec", "-i", "-u", "neurdb", CONTAINER, "tee", f"{workspace}/deployment.json"],
                   input=text, text=True, check=True, stdout=subprocess.DEVNULL)
    request = {**deployment, "operation": "benchmark", "run_id": uuid.uuid4().hex,
               "protocol": "random", "fold": args.fold, "query": args.query}
    meta = {"source": args.source, "target": args.target, "source_checkpoints": sources,
            "workspace": workspace, "experience_db": experience_db, "request": request}
    (output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")

    code = run_worker(CONTAINER, request, output)
    subprocess.run(["docker", "cp", f"{CONTAINER}:{workspace}/benchmark-{request['run_id']}.json",
                    str(output / "results.json")], check=False)
    (output / "reports").mkdir(exist_ok=True)
    subprocess.run(["docker", "cp", f"{CONTAINER}:{workspace}/reports/.", str(output / "reports")], check=False)
    print(f"Saved: {output}\nContainer workspace: {workspace}\nexit={code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
