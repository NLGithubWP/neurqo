"""Collect the per-window records of the online simulator runs from the container into one JSON
(the snapshot behind Table V / Figure 6 is results/benchmark/tkde/online/enhanced_online_sim_final.json)."""
import json, subprocess, re
B = "/tmp/enhanced_explore_train/online_a5"
M = {"Ours": "cbp_shtrig_rbl_lean_cs2_m50_sim", "ShiftHandler": "cbp_shtrig_m50_sim", "fifo": "fifo_m50_sim",
     "reservoir": "reservoir_m50_sim", "keep_all": "keep_all_m50_sim", "frozen": "frozen_m50_sim"}
out = {}
for wl, t in {"stack2": "stack_online2", "job": "job_online", "stats": "stats_online"}.items():
    names = subprocess.run(["docker", "exec", "neurdb_dev_opt", "sh", "-c", f"ls {B}/enhanced_{t}_a5_sim/online/"],
                           capture_output=True, text=True).stdout.split()
    out[wl] = {}
    for label, m in M.items():
        runs = sorted(n for n in names if re.sub(r"_s\d+$", "", n).replace(f"enhanced_{t}_a5_", "") == m)
        out[wl][label] = {}
        for n in runs:
            txt = subprocess.run(["docker", "exec", "neurdb_dev_opt", "cat", f"{B}/enhanced_{t}_a5_sim/online/{n}/windows.jsonl"],
                                 capture_output=True, text=True).stdout
            R = [json.loads(l) for l in txt.splitlines() if l.strip()]
            out[wl][label][n] = [{k: r.get(k, 0) for k in ("learned_ms", "pg_ms", "retrain_s", "diagnose_s", "buffer_s", "retrained", "queries", "phase")} for r in R]
json.dump(out, open("sim_windows_v2.json", "w"))
for wl in out:
    print(wl, {k: len(v) for k, v in out[wl].items()})
print(list(out["stats"]["Ours"].values())[0][0])
