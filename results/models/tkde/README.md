# TKDE extension checkpoints

Not in git: these files ship in [neurqo-tkde-results.zip on Google Drive](https://drive.google.com/file/d/1z6Ed0FSARlm93CZ2mtpvf3rPUKFRse58/view?usp=sharing) (see `results/benchmark/tkde/README.md`).

| Path | Contents |
|---|---|
| `main/<run>/<split>/<fold>/best.pt` | Checkpoint evaluated in Table IV (formal best on the test fold) for NeurQO + Batched + CS on JOB, STACK, and TPC-H, and for NeurQO, + Batched, and + Batched + CS on STATS-CEB. Run names match `results/benchmark/tkde/train/`. |
| `main/<run>/initial.pt` | Initial checkpoint of the run, where still available (JOB, STACK, TPC-H). |
| `mixed/<run>/` | Mixed-workload runs evaluated on STATS-CEB (Figure 5). |
| `online/<stream>/bootstrap_e200.pt` | Warm-start policy from which every online strategy starts (Table V). |
| `online/<stream>/<run>/w*.pt` | Checkpoints retrained by the final online module (Ours), seeds 42, 43, 44. |

Zero-shot transfer runs reuse `main/enhanced_stats_base_r?p200i16` (from STATS-CEB) and the released
SIGMOD checkpoints in `results/models/{job,stack,tpch}` (to STATS-CEB).
