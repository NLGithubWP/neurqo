# TKDE extension results

Data and scripts behind the TKDE-specific results (tables, figures, and numbers) of
"Self-Adaptive Learned Query Optimization" (the TKDE extension of NeurQO). The SIGMOD results
(`results/benchmark/{nqo,tonic,fastgres,...}`, `results/buffers/*.sql`, `results/models/{job,stack,tpch,...}`)
are unchanged and still used for the original rows of Table IV.

The data are not in git. They are released as one archive, [neurqo-tkde-results.zip on Google Drive](https://drive.google.com/file/d/1z6Ed0FSARlm93CZ2mtpvf3rPUKFRse58/view?usp=sharing) (approximately 713 MiB);
unzip it at the repository root to restore three folders:

* `results/benchmark/tkde/`: this folder (reports, configurations, derived tables, online records).
* `results/buffers/tkde/`: execution buffers (SQLite, table `replay_cache`, same format as `results/buffers/*.sql`).
* `results/models/tkde/`: checkpoints of the final runs.

## Layout

| Path | Contents |
|---|---|
| `config/` | Action configurations per workload, STATS-CEB catalog statistics, and the STATS queries excluded because PostgreSQL exceeds 60 s. |
| `train/<run>/` | Final offline runs (reports, `run.json`, `deployment.json`, `catalog.json`). `enhanced_<w>_batchedcs_<split><fold>p200i16` = NeurQO + Batched + CS; `enhanced_stats_{base,batched}_*` = NeurQO / + Batched on STATS-CEB; `enhanced_stats_base_ra` holds the STATS-CEB PostgreSQL baseline (`reports/stats/postgres/baseline.json`) and the non-learned action episodes. Split codes: `bq` base-query, `loo` leave-one-out, `r` random. |
| `batched_encoder/` | + Batched retests of the released JOB/STACK/TPC-H checkpoints (`enhanced_batched_encoder_retest.json`) and the paired encoder timings (8,810 policy requests). |
| `stats_baselines/` | Learned baselines (FASTgres, TONIC, GenJoin, HybridQO, AutoSteer) on STATS-CEB, their PostgreSQL reference, and inference timings. |
| `stats_ceb/` | Derived STATS-CEB tables: NeurQO main-table rows, per-query deltas, action frequencies, and EXPLAIN outputs. |
| `analysis/` | NeurQO / + Batched / + Batched + CS rows for JOB, STACK, and TPC-H. |
| `transfer/` | Zero-shot transfer runs from and to STATS-CEB, mixed-workload runs (`enhanced_mixedft_stats_r?e2`), and `enhanced_transfer_summary.csv`. |
| `online/` | Online adaptation: `enhanced_online_sim_final.json` (Table V, Figure 6), `enhanced_online_sim_ablation_final.json` (Table VI), and per stream (`job`, `stack2`, `stats`): `request_base.json`, `workspace/` (stream, PostgreSQL baseline, EXPLAIN, catalog), and `runs/<run>/windows.jsonl` for every strategy and seed (42, `_s43`, `_s44`). |

## Paper item -> script -> inputs

| Paper item | Script | Inputs |
|---|---|---|
| Table IV, NeurQO rows (JOB/STACK/TPC-H) | `scripts/reproduce/neurqo/enhanced_main_table_neurqo_rows.py` | `results/benchmark/nqo/nqo_runs.csv`, `batched_encoder/`, `train/enhanced_*_batchedcs_*`, `results/buffers/tkde/` |
| Table IV, NeurQO rows (STATS-CEB) | `scripts/reproduce/neurqo/enhanced_stats_main_table.py` | `train/enhanced_stats_*`, `results/buffers/tkde/` |
| Table IV, learned baselines (STATS-CEB) | `scripts/reproduce/common/summarize_stats_learned.py` | `stats_baselines/` |
| Table IV, JOB/STACK/TPC-H rows of the other methods | (released SIGMOD results) | `results/benchmark/overall_performance_comparison.csv` |
| Figure 4, STATS-CEB panel; Sec. V-B per-query numbers | `scripts/reproduce/neurqo/enhanced_stats_per_query.py` | `train/enhanced_stats_base_*`, `stats_ceb/enhanced_pg_explain_full*` |
| Figure 5 | `scripts/reproduce/neurqo/enhanced_transfer_stats_summary.py` | `transfer/` |
| Table V, Figure 6 | `scripts/reproduce/neurqo/enhanced_online_sim_run.py` (runs), `scripts/reproduce/neurqo/enhanced_online_sim_dump.py` (collects) | `online/enhanced_online_sim_final.json` |
| Table VI | same as Table V | `online/enhanced_online_sim_ablation_final.json`, `online/<stream>/runs/` |
| Sec. V-E, STATS-CEB action overhead (2.52%) | `scripts/reproduce/neurqo/enhanced_stats_resource_overhead.py` | `train/enhanced_stats_base_r*`, `results/buffers/tkde/` |

The analysis scripts default to these locations and need no arguments.

The figures and tables themselves are drawn from these results by `scripts/paper/` (see `scripts/paper/README.md`).

## Re-running the online simulator

`scripts/reproduce/neurqo/enhanced_online_sim_run.py` is the driver used for the paper (seeds 42-44);
its docstring lists the strategy specs of every row. It runs `python -m benchmarking.online_stream` in
the `neurdb_dev_opt` container, using `results/models/tkde/online/<stream>/bootstrap_e200.pt` as the start
checkpoint and `results/buffers/tkde/enhanced_<stream>_a5_sim_fixed.sqlite` as the recorded per-action
measurements. The drivers install `pglast` 7.25 in the container when it is missing
(`ensure_pglast` in `scripts/reproduce/docker_train.py`).
`scripts/reproduce/neurqo/enhanced_online_sim_dump.py` collects the per-window records into one JSON.

## Re-running training on STATS-CEB

The STATS-CEB database is not part of the Docker image. Build it from the official STATS-CEB files
(Han et al., VLDB 2022) with `scripts/reproduce/neurqo/prepare_stats_workload.py load <csv-dir> <ddl> <index-sql>`
(database `enhanced_stats`).
