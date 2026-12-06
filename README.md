# Membership Inference Attacks on Gradient Boosting Credit Scoring Models

Code, per-seed results and summary tables for the manuscript

**Membership Inference Attacks and Simple Defences for Gradient Boosting Credit Scoring Models**

Bibek Maharjan, Home & Auto Lending Technology, JPMorgan Chase & Co., Wilmington, DE, USA (bibekmhj7426@gmail.com)

Status: revised manuscript (major revision) for Discover Artificial Intelligence (Springer Nature). This is version 4 of the code and results.
Version 4 adds the analyses requested in peer review (see `REVISION_v4.md`). The version 3 experiments are kept, because the version 4
analyses retrain the same models and read the version 3 per-seed results.

[![DOI](https://zenodo.org/badge/1372404733.svg)](https://doi.org/10.5281/zenodo.22783057)

## What this repository does

A membership inference attack tries to decide, from a model's predicted probabilities, whether a record was in the model's training set.
The code measures this risk for XGBoost, LightGBM and Explainable Boosting Machine (EBM) credit models on three public datasets, and tests
simple defences against non-private controls.

- Datasets: Taiwan Credit (UCI, 30,000 records), Give Me Some Credit (150,000), Home Credit Default Risk (307,511). See `data/README_DATA.md`.
- Partitions: 40 percent member-train, 10 percent member-validation, 25 percent non-member, 25 percent shadow pool; five seeds (42 to 46).
- Attacks: global confidence threshold, class-conditional confidence threshold, shadow-model attack (XGBoost shadows and matched shadows),
  and the online and offline likelihood-ratio attack (LiRA) with 16 reference models of the same size as the target.
- Defences on XGBoost: rounding (K = 5, 10), Laplace noise (0.02, 0.05), regularisation, validation tuning; differentially private logistic
  regression (diffprivlib, epsilon = 1, 5, 10) as a utility-cost reference, with non-private controls.
- Further analyses: predictive AUC on the non-member partition, duplicate records, an ablation of the training recipe (leaf limits, EBM bagging
  and early stopping), and a Home Credit training-set size series with fixed and re-tuned settings.

## Main results (mean and 95 percent interval over five seeds)

| Dataset | Model | Gap | Class-conditional threshold AUC | Shadow attack AUC | LiRA AUC (online) |
|---|---|---|---|---|---|
| Taiwan Credit | XGBoost | 0.195 | 0.593 [0.584, 0.603] | 0.586 [0.578, 0.594] | 0.707 [0.696, 0.718] |
| Taiwan Credit | LightGBM | 0.173 | 0.576 [0.568, 0.585] | 0.569 [0.560, 0.577] | 0.671 [0.662, 0.680] |
| Taiwan Credit | EBM | 0.028 | 0.508 [0.502, 0.515] | 0.506 [0.499, 0.512] | 0.535 [0.533, 0.536] |
| Give Me Some Credit | XGBoost | 0.071 | 0.511 [0.510, 0.512] | 0.514 [0.512, 0.516] | 0.548 [0.544, 0.552] |
| Give Me Some Credit | LightGBM | 0.062 | 0.510 [0.508, 0.511] | 0.510 [0.508, 0.513] | 0.537 [0.534, 0.541] |
| Home Credit | XGBoost | 0.131 | 0.526 [0.525, 0.528] | 0.509 [0.507, 0.511] | 0.556 [0.555, 0.558] |
| Home Credit | XGBoost, 8,000 training records | 0.311 | 0.599 [0.593, 0.605] | 0.607 [0.596, 0.618] | 0.653 [0.645, 0.660] |

All tables of the revised manuscript are produced by `tables_v4.py` from the per-seed JSON files in `results/v3` and `results/v4`.

## Repository structure

```
README.md
REVISION_v4.md                   what version 4 adds, and the reproduction check
LICENSE
requirements.txt                 pinned versions used for the reported results
run_experiments_v3.py            baseline experiments (attacks, defences, controls)
run_revision_v4.py               revision analyses (retrains the v3 models and adds new metrics and attacks)
run_all.sh                       commands for the v3 experiments
run_v4_all.sh                    commands for the v4 analyses
aggregate_v3.py, agg_v4.py       per-seed JSON -> summary CSV tables
tables_v4.py                     all tables of the revised manuscript
figs_concept_v4.py, figs_results_v4.py   figures of the revised manuscript (written to figs/)
scripts/check_data.py            checks the three data files (shape, defaults, SHA-256)
data/README_DATA.md              where to get the data, expected counts, checksums
docs/DIFFPRIVLIB_NOTE.md         compatibility note for diffprivlib 0.6.6
results/v3/, results/summary/    version 3 per-seed results and summaries
results/v4/, results/summary_v4/ version 4 per-seed results and summaries
figs/                            figures of the revised manuscript
legacy_v3/                       figures and figure scripts of the first submission, superseded
legacy_v2/                       version 2 scripts and results, superseded
```

## How to reproduce

```
pip install -r requirements.txt
# put the three data files in data/ (see data/README_DATA.md), then
python scripts/check_data.py data
sh run_all.sh        # version 3 experiments (skips result files that already exist)
sh run_v4_all.sh     # version 4 analyses, about 8 to 10 hours on a 2-core machine
python agg_v4.py
python figs_concept_v4.py figs/ && python figs_results_v4.py figs/
```

## Differential privacy caveats

The differentially private logistic regression uses diffprivlib (objective perturbation, pure epsilon-differential privacy with delta = 0) with
inputs standardised by a scaler fitted on the training data without noise, and rows clipped to norm 5. Median imputation and label encoding are
also fitted without noise. The stated epsilon therefore applies to the fitting step given fixed preprocessing, not to the whole pipeline.

## Licence and data

Code: MIT licence (see `LICENSE`). The datasets are not redistributed. Kaggle data are governed by the competition rules. No proprietary bank data
or employer data were used.

## Citation

If you use this code or the results, please cite the manuscript when it is published, and the archived code record
https://doi.org/10.5281/zenodo.22783057 (check that the record shows version 4).
