"""Driver for the TKDE online-adaptation results (Tables V and VI, Figure 6): CPU-only 5-action
simulator runs, no PostgreSQL execution. This is the exact driver used for the paper (seeds 42-44).

    python3 scripts/reproduce/neurqo/enhanced_online_sim_run.py WL SPEC [SPEC ...] [--seeds 42 43 44]

WL in {stack2, job, stats}. SPEC = strategy[+shtrigger|+shftrigger|+trigger][@opts]. Paper runs:
  Ours                    cbp+shtrigger@rbl_lean_cs2
  ShiftHandler            cbp+shtrigger
  FIFO / Reservoir / Keep-All / Frozen   fifo / reservoir / keep_all / frozen
  w/o loss estimation     cbp+shtrigger@lean_cs2      (tag _abl2)
  w/o data selection      cbp+shtrigger@rbl_cs2       (tag _abl2)
  w/o initial retraining  cbp+shtrigger@rbl_lean
Runs execute "python -m benchmarking.online_stream" inside the neurdb_dev_opt container. Inputs
(released): base request results/benchmark/tkde/online/<WL>/request_base.json; its workspace files
(stream.json, pg_baseline.json, explain.json, action-config.json, catalog.json, compatibility.json)
in results/benchmark/tkde/online/<WL>/workspace/; start checkpoint
results/models/tkde/online/<tag>/bootstrap_e200.pt; recorded per-action measurements
results/buffers/tkde/enhanced_<tag>_a5_sim_fixed.sqlite. Copy them to the container paths named in
the request (/tmp/enhanced_explore_train/...) before running. Outputs:
<workspace>_sim/online/<run>/windows.jsonl; enhanced_online_sim_dump.py collects them.
"""

import json, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
REL = ROOT / "results" / "benchmark" / "tkde" / "online"
LOGS = ROOT / "results" / "training" / "online_sim_logs"
TAG = {"stack2": ("stack_online2_a5", "stack2"), "job": ("job_online_a5", "job"), "stats": ("stats_online_a5", "stats")}
SIGNALS = {"shtrigger": ["shift", "periodic"], "shftrigger": ["shift", "periodic", "followup"],
           "trigger": ["shift", "regret", "periodic"]}
SRC = "/tmp/enhanced_explore_train/online_a5/sim_source"
args = sys.argv[1:]
seeds = [42]
if "--seeds" in args:
    i = args.index("--seeds"); seeds = [int(x) for x in args[i + 1:]]; args = args[:i]
wl, specs = args[0], args[1:]
tag, d = TAG[wl]
sys.path.insert(0, str(ROOT / "scripts" / "reproduce"))
from docker_train import ensure_pglast  # noqa: E402
ensure_pglast("neurdb_dev_opt")
base = json.loads((REL / d / "request_base.json").read_text())
LOGS.mkdir(parents=True, exist_ok=True)
log = LOGS / f"sim_{wl}.log"
for seed in seeds:
    for spec in specs:
        spec, _, opt = spec.partition("@")
        # @rb  = rollback guard (2 windows, 10% margin), retrain from the restored model
        # @rbs = @rb but no guard on a detected-shift window
        # @rbl = @rbs and retrains continue from the newest model (rollback only changes serving)
        strategy, _, flag = spec.partition("+")
        tg = {"": "", "shtrigger": "_shtrig", "shftrigger": "_shftrig", "trigger": "_trig"}[flag]
        name = f"enhanced_{tag}_{strategy}{tg}{'_' + opt if opt else ''}_m50_sim" + ("" if seed == 42 else f"_s{seed}")
        req = dict(base, name=name, strategy=strategy, seed=seed, simulate=True, trigger=bool(flag),
                   seed_experience_db=f"/tmp/enhanced_explore_train/experience/enhanced_{tag}_sim_fixed.sqlite",
                   experience_db=f"/tmp/enhanced_explore_train/experience/enhanced_{tag}_sim_fixed.sqlite",
                   prune_checkpoints=True, workspace=base["stream"].rsplit("/", 1)[0] + "_sim")
        # extra opt parts: _lean = train on buffer + newest window only; _cs<K> = cold start
        guard, *parts = opt.split("_") if opt else [""]
        if guard in ("rb", "rbs", "rbl"):
            req.update(rollback_windows=2, rollback_margin=0.1,
                       rollback_skip_shift=guard in ("rbs", "rbl"),
                       rollback_base="latest" if guard == "rbl" else "previous")
        for part in parts:
            if part == "lean":
                req["train_recent_windows"] = 1
            elif part.startswith("cs"):
                req["warmup_retrain"] = int(part[2:])
            else:
                raise SystemExit(f"unknown opt part {part}")
        if flag:
            req["trigger_signals"] = SIGNALS[flag]
        else:
            req.pop("trigger_signals", None)
        t = time.time()
        with open(log, "a") as f:
            f.write(f"=== {time.strftime('%H:%M:%S')} start {name}\n"); f.flush()
            p = subprocess.run(["docker", "exec", "-i", "-u", "neurdb", "-e", f"PYTHONPATH={SRC}/src", "-w", SRC,
                                "neurdb_dev_opt", "python", "-u", "-m", "benchmarking.online_stream",
                                "--workspace", req["workspace"]], input=json.dumps(req), text=True,
                               stdout=f, stderr=subprocess.STDOUT)
            f.write(f"=== {time.strftime('%H:%M:%S')} end {name} rc={p.returncode} {time.time() - t:.0f}s\n")
        print(name, "rc", p.returncode, f"{time.time() - t:.0f}s", flush=True)
