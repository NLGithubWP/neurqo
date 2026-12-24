# Paper figures

These scripts draw the figures of the paper "NeurQO: Query Optimization as a Learnable Function" from the released
results. They do not run experiments. Run them from the repository root, for example
`python3 scripts/paper/plot_decomposition_depth.py`. Every output goes to `scripts/paper/figs/`, which is not
tracked.

The inputs are `results/benchmark/` and `all_record.md`. `all_record.md` summarizes the results in
`results/benchmark/overall_performance_comparison.csv`, `results/benchmark/nqo/*.csv`, and the analysis logs
`results/benchmark/nqo/analyze_nqo_*.log`. `revision_record.py` reads it.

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

The numbers in the tables, and in Figure 6(b), come from `results/benchmark/overall_performance_comparison.csv` and
the `results/benchmark/nqo/analyze_nqo_*.log` files. Each `analyze_nqo_*.py` script regenerates its log from the
CSVs in the same folder.

The options `--two-by-two`, `--one-row`, `--stats-row`, `--tkde` and `--with-stats` draw the figures of the TKDE
extension. They need the TKDE results, which are on the `tkde` branch.
