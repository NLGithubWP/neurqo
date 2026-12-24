# Paper figures and tables

These scripts draw the figures and tables of the two NeurQO papers from the released results. They do not run
experiments. Run them from the repository root, for example
`python3 scripts/paper/plot_online_process.py --one-column`. Every output goes to `scripts/paper/figs/`, which is
not tracked.

Inputs:

* `results/benchmark/` (in git): SIGMOD results and the analysis logs `results/benchmark/nqo/analyze_nqo_*.log`.
* `results/benchmark/tkde/` (released as `neurqo-tkde-results.zip`, see `results/benchmark/tkde/README.md`):
  TKDE results.
* `all_record.md`: a summary of the SIGMOD results (`results/benchmark/overall_performance_comparison.csv`,
  `results/benchmark/nqo/*.csv`, and the `analyze_nqo_*.log` files). `revision_record.py` reads it.

## TKDE: "Self-Adaptive Learned Query Optimization"

| Paper item | Command | Output |
|---|---|---|
| Table IV | `build_overall_tkde.py` | `overall_performance_tkde.csv`, `overall_performance_tkde.md` |
| Figure 4 | `plot_smrl_preworkloads_triptych.py --two-by-two` | `smrl_action_delta_2x2_tkde.pdf` |
| Figure 5 | `plot_task21_zero_shot_speedup.py --tkde` (run `build_overall_tkde.py` first) | `transfer_zero_shot_tkde.pdf` |
| Table V | `table_online_sim.py` | `online_sim_table.tex` |
| Table VI | `table_online_ablation_final.py` | `online_ablation_table.tex` |
| Figure 6 | `plot_online_process.py --one-column` | `online_process_onecol.pdf` |

`table_online_ablation_final.py` also rewrites the snapshot
`results/benchmark/tkde/online/enhanced_online_sim_ablation_final.json` from the per-window records in
`results/benchmark/tkde/online/<stream>/runs/`. The rewritten file has the same content as the released one.

## SIGMOD: "NeurQO: Query Optimization as a Learnable Function"

| Paper item | Command | Output |
|---|---|---|
| Figure 4 | `plot_smrl_preworkloads_triptych.py` | `smrl_action_delta_all_avg.pdf` |
| Figure 5 | `plot_revision_learning_efficiency.py` | `task1_standardmdp_rl_*_curve_smooth.pdf`, `learning_efficiency_legend.pdf` |
| Figure 6(a) | `plot_task21_zero_shot_speedup.py` | `task21_single_source_zero_shot_speedup.pdf` |
| Figure 7 | `plot_action_distribution.py` | `action_distribution_hml_mean_triptych.pdf` |
| Figure 8 | `plot_action_importance_random.py` | `action_importance_random_speedup.pdf` |
| Figure 9 | `plot_decomposition_depth.py` | `decomposition_depth_job.pdf`, `decomposition_depth_stack.pdf` |
| Figure 10 | `plot_overhead_ratio.py` | `learning_inference_ratio.pdf` |

Figure 5: the curves start at training iteration 0, the first recorded checkpoint. The published figure also
shows points before iteration 0, starting from the untrained policy, which is equivalent to choosing actions at
random. These points are not in the released records, so this script does not draw them.

The numbers in the SIGMOD tables, and in Figure 6(b), come from `results/benchmark/overall_performance_comparison.csv`
and the `results/benchmark/nqo/analyze_nqo_*.log` files. Each `analyze_nqo_*.py` script regenerates its log from
the CSVs in the same folder.

## Variants not used in either paper

* `plot_smrl_preworkloads_triptych.py --one-row` and `--stats-row`
* `plot_action_distribution.py --with-stats`
* `plot_online_process.py` without `--one-column`, which draws one figure per stream and a shared legend
