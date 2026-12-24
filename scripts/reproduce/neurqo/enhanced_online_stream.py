#!/usr/bin/env python3
"""Host launcher for the STATS online-training study (``benchmarking.online_stream``).

The container workspace is staged once (source, initial checkpoint) and
then reused by every operation, so all runs of the study share one source
snapshot, one catalog and one Action config.

    enhanced_online_stream.py stage --workspace W --initial-checkpoint host.pt
    enhanced_online_stream.py run   --workspace W --request request.json --log host.log
    enhanced_online_stream.py fetch --workspace W --output results/.../online/<name>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/reproduce"))

from docker_train import ensure_pglast, stage_source  # noqa: E402

CONTAINER = "neurdb_dev_opt"
BASE = "/tmp/enhanced_explore_train/"


def docker(*args, user="neurdb", check=True):
    return subprocess.run(["docker", "exec", "-u", user, CONTAINER, *map(str, args)], check=check)


def check_workspace(workspace: str) -> None:
    if not workspace.startswith(BASE) or "/enhanced_" not in workspace:
        raise SystemExit(f"workspace must be {BASE}enhanced_*: {workspace}")


def stage(args) -> int:
    check_workspace(args.workspace)
    if subprocess.run(["docker", "exec", CONTAINER, "test", "-e", args.workspace]).returncode == 0:
        raise SystemExit(f"workspace exists: {args.workspace}")
    docker("mkdir", "-p", args.workspace)
    stage_source(CONTAINER, args.workspace)
    ensure_pglast(CONTAINER)
    if args.initial_checkpoint:
        target = f"{args.workspace}/initial.pt"
        subprocess.run(["docker", "cp", str(args.initial_checkpoint), f"{CONTAINER}:{target}"], check=True)
        docker("chown", "neurdb", target, user="root")
    print(f"staged {args.workspace}")
    return 0


def run(args) -> int:
    check_workspace(args.workspace)
    request = json.loads(args.request.read_text())
    request["workspace"] = args.workspace
    source = f"{args.workspace}/source"
    command = [
        "docker", "exec", "-i", "-u", "neurdb", "-e", f"PYTHONPATH={source}/src", "-w", source,
        CONTAINER, "python", "-u", "-m", "benchmarking.online_stream", "--workspace", args.workspace,
    ]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("a") as log:
        log.write(f"=== request {json.dumps(request)[:2000]}\n")
        log.flush()
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log,
                                   stderr=subprocess.STDOUT, text=True)
        process.stdin.write(json.dumps(request))
        process.stdin.close()
        return process.wait()


def fetch(args) -> int:
    check_workspace(args.workspace)
    if not any(part.startswith("enhanced_") for part in args.output.parts):
        raise SystemExit("output path must contain an enhanced_* component")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.items:
        subprocess.run(["docker", "cp", f"{CONTAINER}:{args.workspace}/{name}", str(args.output)],
                       check=False)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("stage")
    p.add_argument("--workspace", required=True)
    p.add_argument("--initial-checkpoint", type=Path)
    p = sub.add_parser("run")
    p.add_argument("--workspace", required=True)
    p.add_argument("--request", type=Path, required=True)
    p.add_argument("--log", type=Path, required=True)
    p = sub.add_parser("fetch")
    p.add_argument("--workspace", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--items", nargs="+", default=["reports", "online", "explain.json",
                                                   "compatibility.json", "catalog.json"])
    args = parser.parse_args(argv)
    return {"stage": stage, "run": run, "fetch": fetch}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
