# Version 4: analyses added for the major revision (Discover Artificial Intelligence)

Version 4 adds analyses requested in the peer review of the manuscript. It keeps all version 3 experiment code and results, which the version 4 analyses need.
The v3 results in `results/v3/` and `results/summary/` are unchanged.

## What is new

| File | Purpose |
|---|---|
| `run_revision_v4.py` | Revision analyses. Retrains the v3 models with the same seeds and checks that train and validation AUC equal `results/v3`, then adds the new metrics and attacks |
| `run_v4_all.sh` | The commands used, in order |
| `agg_v4.py` | Summary CSV tables from `results/v4/` (paired differences, reproduction check, duplicates, tied scores) |
| `tables_v4.py` | Builds every table of the revised manuscript from the per-seed JSON files |
| `figs_concept_v4.py`, `figs_results_v4.py`, `figs/` | Figures 1 to 5 of the revised manuscript |
| `results/v4/` | One JSON file per task, dataset and seed |
| `results/summary_v4/` | Summary CSV tables |

## Tasks in `run_revision_v4.py`

- `main`: non-member AUC for every model, defence and control; class-conditional threshold attack; LightGBM with
  reg_lambda = 1 and subsample_freq = 1 (the settings stated in the first manuscript); matched (same-class) shadow models for
  LightGBM and EBM; duplicate records across member-train and non-member partitions and an attack sensitivity check without them;
  share of tied released scores under rounding and noise.
- `ablation`: one change at a time to the training recipe (XGBoost leaf-wise with 31 leaves; LightGBM with 63 leaves and no
  minimum leaf size; EBM with one outer bag; EBM with one outer bag and no early stopping, 2,000 rounds).
- `size`: XGBoost re-tuned at each Home Credit subsample size (same procedure as the validation-tuned model), with matched shadows.
- `lira`: online and offline likelihood-ratio attack (Carlini et al. 2022) with 16 reference models of the same training-set size
  and recipe as the target.

## Reproduction check

Every model of version 3 was retrained with the same seeds and library versions (`requirements.txt`). Train and validation AUC
were identical to `results/v3` for all models and seeds except the differentially private logistic regression on Home Credit,
which differed by at most 0.003 between environments. See `results/summary_v4/main_reproduction_check.csv`.

## How to run

```
pip install -r requirements.txt
python scripts/check_data.py data
sh run_v4_all.sh          # from the repository root; about 8 to 10 hours on a 2-core machine
python agg_v4.py
python figs_concept_v4.py figs/ && python figs_results_v4.py figs/
```

Each run skips result files that already exist, so an interrupted run can be resumed.
