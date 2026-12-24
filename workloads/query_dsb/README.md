# DSB SF1 workload

This corpus covers the 37 main PostgreSQL templates from [Microsoft DSB](https://github.com/microsoft/dsb): 15 single-block aggregate templates and 22 multi-block templates. It excludes the 15 optional derived SPJ templates. The data is already loaded as `enhanced_dsb_sf1` in the development container.

The generator produces four instances per template in each of two parameter distributions, A and B, for 296 files before deduplication. The retained corpus has 255 query-instance files and 263 SQL statements. `manifest.json` records the upstream revision, generation parameters, file hashes, duplicate mappings, and workload splits. Identical normalized SQL files are deduplicated across the whole corpus, retaining A first. The older 15-template pilot and its results are separate.

| Protocol | Test fold a | Test fold b | Test fold c |
| --- | ---: | ---: | ---: |
| Base Query (whole templates) | 85 | 87 | 83 |
| Leave-One-Out (variants held out per template) | 85 | 85 | 85 |
| Random (individual instances) | 85 | 85 | 85 |

In each protocol, the test folds partition all 255 instances and each training fold is the complement of its test fold. The manifest also defines a separate A-to-B parameter-shift evaluation with 148 training and 107 test instances. That split is not a fourth cross-validation fold.

Keep each SQL file as one workload instance. The eight `query039` variants each contain two SELECT statements; any future runner must execute and verify both result sets and charge both statements to the same instance. The existing single-statement DSB pilot runner is not used for this corpus. No benchmark results or models have been generated for these folds yet.

To regenerate the files with the upstream `dsqgen` and `distcomp` already built:

```bash
python scripts/reproduce/neurqo/prepare_dsb_workload.py generate /path/to/dsb /tmp/dsb-raw
python scripts/reproduce/neurqo/prepare_dsb_workload.py prepare /tmp/dsb-raw /tmp/dsb-sf1-queries
```

Use the upstream revision recorded in the manifest. The `prepare` step requires `pglast` (the `predicate-distribution` Python extra). Neither step connects to the database.
