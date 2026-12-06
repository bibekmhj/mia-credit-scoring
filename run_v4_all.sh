#!/bin/sh
mkdir -p logs
# Revision analyses (v4), in the order they were run. Run from the repository root.
P="python3 run_revision_v4.py --out results/v4"
$P --task main --datasets Taiwan                                   >> logs/v4_main_taiwan.txt 2>&1
$P --task main --datasets GMSC                                     >> logs/v4_main_gmsc.txt 2>&1
$P --task ablation --datasets Taiwan                               >> logs/v4_ablation_taiwan.txt 2>&1
for n in 20000 40000 80000 160000; do
  $P --task size --datasets HomeCredit --subsample $n              >> logs/v4_size.txt 2>&1
done
$P --task lira --datasets Taiwan --models XGBoost LightGBM LR DPLR_eps5 regularised tuned_xgb EBM >> logs/v4_lira_taiwan.txt 2>&1
$P --task lira --datasets HomeCredit --subsample 20000 --models XGBoost LightGBM LR regularised tuned_xgb >> logs/v4_lira_hc20k.txt 2>&1
$P --task main --datasets HomeCredit                               >> logs/v4_main_hc.txt 2>&1
$P --task lira --datasets GMSC --models XGBoost LightGBM LR regularised tuned_xgb >> logs/v4_lira_gmsc.txt 2>&1
$P --task ablation --datasets HomeCredit --subsample 80000         >> logs/v4_ablation_hc80k.txt 2>&1
$P --task lira --datasets HomeCredit --subsample 80000 --models XGBoost LightGBM LR tuned_xgb >> logs/v4_lira_hc80k.txt 2>&1
$P --task ablation --datasets GMSC                                 >> logs/v4_ablation_gmsc.txt 2>&1
$P --task lira --datasets HomeCredit --models XGBoost LR tuned_xgb >> logs/v4_lira_hc.txt 2>&1
echo ALLDONE >> logs/v4_done.txt
