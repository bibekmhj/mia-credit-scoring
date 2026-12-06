"""Tables for the revised manuscript. All values are read from results/v3 and results/v4 per-seed JSON files."""
import glob, json, os
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
V3, V4 = os.path.join(ROOT, "results", "v3"), os.path.join(ROOT, "results", "v4")
SEEDS = [42, 43, 44, 45, 46]
DSN = {"Taiwan": "Taiwan Credit", "GMSC": "Give Me Some Credit", "HomeCredit": "Home Credit"}

def j(path):
    return json.load(open(path)) if os.path.exists(path) else None

def v3(tag, s): return j(os.path.join(V3, f"{tag}_seed{s}.json"))
def v4(tag, s): return j(os.path.join(V4, f"{tag}_seed{s}.json"))

def dig(d, path):
    for p in path.split("/"):
        if d is None or p not in d: return None
        d = d[p]
    return d

def vals(getter):
    out = [getter(s) for s in SEEDS]
    return [x for x in out if x is not None]

def ci(v):
    v = np.asarray(v, float); n = len(v)
    if n == 0: return None
    m = v.mean()
    if n < 2: return (m, np.nan, np.nan, np.nan, n)
    sd = v.std(ddof=1); h = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)
    return (m, sd, m - h, m + h, n)

def f3(x, d=3):
    if x is None or (isinstance(x, float) and np.isnan(x)): return "n/a"
    s = f"{x:.{d}f}"
    return "0." + "0" * d if s in ("-0." + "0" * d,) else s

def mci(v, d=3, pct=False):
    c = ci(v)
    if c is None: return "n/a"
    k = 100 if pct else 1
    if np.isnan(c[2]): return f3(c[0] * k, d)
    return f"{f3(c[0]*k, d)} [{f3(c[2]*k, d)}, {f3(c[3]*k, d)}]"

def msd(v, d=3):
    c = ci(v)
    if c is None: return "n/a"
    return f"{f3(c[0], d)} ({f3(c[1], d)})"

def m(v, d=3, pct=False):
    c = ci(v)
    return "n/a" if c is None else f3(c[0] * (100 if pct else 1), d)

# ---------------------------------------------------------------- source of each baseline row
# (dataset tag in v3, model name in v3, v4 file tag, v4 model name)
BASE_ROWS = [
    ("Taiwan", "Taiwan", "XGBoost", "main_Taiwan", "XGBoost", "XGBoost"),
    ("Taiwan", "Taiwan", "LightGBM", "main_Taiwan", "LightGBM", "LightGBM"),
    ("Taiwan", "Taiwan", "EBM", "main_Taiwan", "EBM", "EBM"),
    ("Taiwan", "Taiwan", "LogisticRegression", "main_Taiwan", "LogisticRegression", "Logistic regression"),
    ("GMSC", "GMSC", "XGBoost", "main_GMSC", "XGBoost", "XGBoost"),
    ("GMSC", "GMSC", "LightGBM", "main_GMSC", "LightGBM", "LightGBM"),
    ("GMSC", "GMSC", "EBM", "main_GMSC", "EBM", "EBM"),
    ("GMSC", "GMSC", "LogisticRegression", "main_GMSC", "LogisticRegression", "Logistic regression"),
    ("HomeCredit", "HomeCredit", "XGBoost", "main_HomeCredit", "XGBoost", "XGBoost (full data)"),
    ("HomeCredit", "HomeCredit", "LightGBM", "main_HomeCredit", "LightGBM", "LightGBM (full data)"),
    ("HomeCredit", "HomeCredit", "LogisticRegression", "main_HomeCredit", "LogisticRegression", "Logistic regression (full data)"),
    ("HomeCredit", "HomeCredit_TREES80000", "XGBoost", "ablation_HomeCredit_sub80000", "XGBoost", "XGBoost (80,000 subsample)"),
    ("HomeCredit", "HomeCredit_TREES80000", "LightGBM", "ablation_HomeCredit_sub80000", "LightGBM", "LightGBM (80,000 subsample)"),
    ("HomeCredit", "HomeCredit_EBM80000", "EBM", "ablation_HomeCredit_sub80000", "EBM", "EBM (80,000 subsample)"),
]

def g3(tag, model, path, kind="baseline"):
    return vals(lambda s: dig(v3(tag, s), f"{kind}/{model}/{path}"))

def g4(tag, model, path):
    return vals(lambda s: dig(v4(tag, s), f"models/{model}/{path}"))

# ---------------------------------------------------------------- Table 1 datasets
def table_datasets():
    dup = {"Taiwan": ("35 pairs (70)", "5 to 11"), "GMSC": ("351 groups (960)", "161 to 181"), "HomeCredit": ("0", "0")}
    rows = [["Taiwan Credit", "30,000", "23", "22.1% (6,636)", *dup["Taiwan"], "12,000", "3,000", "7,500", "7,500"],
            ["Give Me Some Credit", "150,000", "10", "6.7% (10,026)", *dup["GMSC"], "60,000", "15,000", "37,500", "37,500"],
            ["Home Credit", "307,511", "120", "8.1% (24,825)", *dup["HomeCredit"], "123,004", "30,751", "76,877", "76,879"]]
    return dict(number=1, caption="Datasets and partition sizes",
                header=[["Dataset", "Records", "Features", "Default rate (defaults)", "Exact duplicates (records)", "Member records with a copy in non-member", "Member-train", "Member-valid.", "Non-member", "Shadow pool"]],
                rows=rows, widths=[0.9, 0.6, 0.55, 0.7, 0.7, 0.75, 0.6, 0.55, 0.55, 0.55], size=7.5,
                note="Features exclude the record identifier and the target. Exact duplicates are records identical in all features and the label; the range in the sixth column is over the five seeds.")

# ---------------------------------------------------------------- Table 2 model settings
def table_settings():
    rows = [
        ["XGBoost baseline", "200 trees, max depth 6, learning rate 0.1, row subsample 0.8, column subsample 0.8, reg_lambda 1.0, level-wise growth (up to 64 leaves per tree), min_child_weight 1, hist method"],
        ["LightGBM baseline (as run)", "200 trees, max depth 6, learning rate 0.1, column subsample 0.8, num_leaves 31 (default), min_child_samples 20 (default), reg_lambda 0 (default), row subsampling inactive (subsample_freq 0), leaf-wise growth"],
        ["LightGBM, stated settings", "As run, plus reg_lambda 1.0 and subsample 0.8 with subsample_freq 1 (Section 5.5)"],
        ["EBM (InterpretML 0.7.8 defaults)", "14 outer bags, early stopping (100 rounds, tolerance 1e-5) on an internal 15% validation split, learning rate 0.015, max_bins 1,024, two-leaf trees, min_samples_leaf 4, interactions '3x', at most 50,000 rounds"],
        ["Regularised XGBoost", "100 trees, max depth 3, reg_lambda 10, otherwise as baseline (values fixed by hand)"],
        ["Validation-tuned XGBoost", "Depth in {3, 4, 6} and number of trees by early stopping (30 rounds, at most 400) on member-validation AUC; otherwise as baseline"],
        ["Logistic regression", "Standardised inputs, L2 penalty, C = 1.0, L-BFGS, max 1,000 iterations; clipped control: rows clipped to norm 5 before fitting"],
        ["DP logistic regression", "diffprivlib 0.6.6, objective perturbation, epsilon in {1, 5, 10}, delta = 0, data_norm 5.0, C = 1.0, standardised inputs"],
        ["Shadow meta-classifier", "Logistic regression (L2, C = 1.0) on [p0, p1, max(p0, p1), H(p), p[y]]; 4 shadow models on random 60% of the shadow pool"],
        ["LiRA", "16 reference models per target, each on a random sample of the target's training size from member-train, non-member and shadow pool; global variance"],
    ]
    return dict(number=2, caption="Model and attack settings", header=[["Model or attack", "Settings"]], rows=rows,
                widths=[1.7, 4.8], size=8.5, left_cols=[1])

# ---------------------------------------------------------------- Table 3 experimental configurations
def table_configs():
    rows = [
        ["Baselines", "XGBoost, LightGBM, EBM, logistic regression", "Untuned defaults (Table 2)", "Threshold, class-cond., shadow (XGBoost and matched), LiRA", "Model type", "Split, seeds, data"],
        ["Training-set size", "XGBoost on Home Credit subsamples of 20,000 to 160,000 records", "Fixed baseline settings, and re-tuned at each size", "Same as baselines; LiRA at 8,000 and 32,000 member-train records", "Number of records, tuning", "Partition shares, model recipe within each setting"],
        ["Ablation", "XGBoost leaf-wise (31 leaves); LightGBM 63 leaves and min 1 per leaf; LightGBM stated settings; EBM 1 bag; EBM 1 bag without early stopping", "One change at a time", "Threshold, class-cond., shadow (XGBoost and matched)", "Tree growth, leaf limits, bagging, early stopping", "Data, split, everything else in the recipe"],
        ["Output defences", "Rounding K = 5, 10; Laplace noise 0.02, 0.05 on p1", "Applied to the XGBoost baseline outputs", "Threshold, class-cond., matched shadow (same post-processing)", "Released probabilities", "Fitted model"],
        ["Model defences", "Regularised XGBoost; validation-tuned XGBoost", "Retrained on member-train", "Threshold, class-cond., matched shadow; LiRA", "Model capacity", "Data, split"],
        ["DP reference and controls", "DP logistic regression eps 1, 5, 10; logistic regression with and without row clipping", "Standardised inputs, norm 5", "Threshold, class-cond., matched shadow; LiRA (eps = 5)", "Privacy mechanism", "Model class, clipping (control)"],
    ]
    return dict(number=3, caption="Experimental groups, attacker knowledge and controlled variables",
                header=[["Group", "Targets", "Settings", "Attacks (attacker knowledge)", "Varied", "Held fixed"]], rows=rows,
                widths=[0.85, 1.45, 1.0, 1.25, 0.95, 1.0], size=8, left_cols=[1, 2, 3, 4, 5],
                note="Threshold attacks need only the released probabilities and the record's label. The shadow attack also needs a pool of labelled records from the same population and the training recipe (matched) or a default XGBoost recipe. LiRA trains reference models that may include the candidate records and is an audit-strength attack. All groups use the same five splits per dataset.")

# ---------------------------------------------------------------- helpers for baseline rows
def base_metric(row, path, prefer="v4"):
    ds, tag3, m3, tag4, m4, _ = row
    if prefer == "v4":
        v = g4(tag4, m4, path)
        if v: return v
    v = g3(tag3, m3, path)
    if v: return v
    return g4(tag4, m4, path)

def matched_vals(row):
    ds, tag3, m3, tag4, m4, _ = row
    v = g4(tag4, m4, "shadow_matched/auc")
    return v if v else g3(tag3, m3, "shadow_matched/auc")

def group_rows(rows, fn):
    out, last = [], None
    for r in rows:
        if r[0] != last:
            out.append(["## " + DSN[r[0]]] + [""] * 0); last = r[0]
        out.append(fn(r))
    return out

# ---------------------------------------------------------------- Table 4 baseline performance
def table_baseline_perf():
    def fn(r):
        return [r[5], msd(base_metric(r, "train_auc")), msd(base_metric(r, "val_auc")), msd(base_metric(r, "nonmember_auc")), msd(base_metric(r, "gap"))]
    rows = group_rows(BASE_ROWS, fn)
    for x in rows:
        if x[0].startswith("##"): x += [""] * 4
    return dict(number=4, caption="Predictive performance of the baseline models, mean (SD) over five seeds",
                header=[["Model", "Train AUC", "Validation AUC", "Non-member AUC", "Gap"]], rows=rows,
                widths=[2.3, 1.05, 1.05, 1.05, 1.05], size=9,
                note="Gap is train AUC minus validation AUC. Non-member AUC is measured on the non-member partition, which was never used for training or model selection. The 80,000-record Home Credit rows use the same subsamples and splits for all three models.")

# ---------------------------------------------------------------- Table 5 attack AUC for baselines
def table_attack_auc():
    def fn(r):
        return [r[5], m(base_metric(r, "gap")), mci(base_metric(r, "threshold/auc")), mci(base_metric(r, "cc_threshold/auc")),
                mci(base_metric(r, "shadow_xgb/auc", prefer="v3")), mci(matched_vals(r)).replace("n/a", "-")]
    rows = group_rows(BASE_ROWS, fn)
    for x in rows:
        if x[0].startswith("##"): x += [""] * 5
    return dict(number=5, caption="Attack AUC-ROC for the baseline models, mean [95% CI] over five seeds",
                header=[["Model", "Gap", "Global threshold", "Class-conditional threshold", "Shadow, XGBoost shadows", "Shadow, matched shadows"]],
                rows=rows, widths=[1.65, 0.45, 1.1, 1.1, 1.1, 1.1], size=8,
                note="Chance is 0.50. Matched shadows copy the target's own training recipe; for XGBoost the two shadow columns are identical. Matched EBM shadows were not run on the Home Credit subsample because of run time (-).")

# ---------------------------------------------------------------- Table 6 LiRA
LIRA_SETS = [("Taiwan", "lira_Taiwan_K16", "Taiwan Credit (12,000 member-train)"),
             ("GMSC", "lira_GMSC_K16", "Give Me Some Credit (60,000)"),
             ("HC8", "lira_HomeCredit_sub20000_K16", "Home Credit, 20,000-record subsample (8,000)"),
             ("HC32", "lira_HomeCredit_sub80000_K16", "Home Credit, 80,000-record subsample (32,000)"),
             ("HCfull", "lira_HomeCredit_K16", "Home Credit, full data (123,004)")]
LIRA_MODELS = [("XGBoost", "XGBoost"), ("LightGBM", "LightGBM"), ("EBM", "EBM"), ("regularised", "Regularised XGBoost"),
               ("tuned_xgb", "Validation-tuned XGBoost"), ("LR", "Logistic regression"), ("DPLR_eps5", "DP logistic regression, eps = 5")]

def lira_rows():
    rows = []
    for key, tag, title in LIRA_SETS:
        present = [(mk, ml) for mk, ml in LIRA_MODELS if g4(tag, mk, "lira_online/auc")]
        if not present: continue
        rows.append(["## " + title] + [""] * 6)
        for mk, ml in present:
            n = len(g4(tag, mk, "lira_online/auc"))
            rows.append([ml + ("" if n == 5 else f" (n = {n})"), m(g4(tag, mk, "gap")), mci(g4(tag, mk, "lira_online/auc")),
                         mci(g4(tag, mk, "lira_online/tpr_fpr1"), 2, pct=True), mci(g4(tag, mk, "lira_online/tpr_fpr0.1"), 2, pct=True),
                         mci(g4(tag, mk, "lira_offline/auc")), mci(g4(tag, mk, "lira_offline/tpr_fpr1"), 2, pct=True)])
    return rows

def table_lira(number=6):
    return dict(number=number, caption="Likelihood-ratio attack (LiRA) with 16 reference models, mean [95% CI] over five seeds",
                header=[["Target", "Gap", "Online AUC", "Online TPR at 1% FPR (%)", "Online TPR at 0.1% FPR (%)", "Offline AUC", "Offline TPR at 1% FPR (%)"]],
                rows=lira_rows(), widths=[1.55, 0.45, 1.0, 0.95, 0.95, 1.0, 0.85], size=8,
                note="Chance is AUC 0.50 and TPR equal to FPR (1% and 0.1%). Online LiRA uses reference models with and without each record; offline LiRA uses only those without it. Reference models have the same training-set size and recipe as the target.")

# ---------------------------------------------------------------- Table 7 size series
SIZES = [(20000, "8,000"), (40000, "16,000"), (80000, "32,000"), (160000, "64,000"), (0, "123,004")]

def size_vals(n, setting, path):
    if n:
        return g4(f"size_HomeCredit_sub{n}", "XGBoost" if setting == "fixed" else "tuned_xgb", path)
    mdl = "XGBoost" if setting == "fixed" else "tuned_xgb"
    v = g4("main_HomeCredit", mdl, path)
    if v: return v
    kind = "baseline" if setting == "fixed" else "defences"
    return g3("HomeCredit", mdl, path, kind)

def size_matched(n, setting):
    if n: return size_vals(n, setting, "shadow_matched/auc")
    return g3("HomeCredit", "XGBoost" if setting == "fixed" else "tuned_xgb", "shadow_matched/auc", "baseline" if setting == "fixed" else "defences")

def size_tpr(n, setting, k):
    if n: return size_vals(n, setting, f"shadow_matched/tpr_fpr{k}")
    return g3("HomeCredit", "XGBoost" if setting == "fixed" else "tuned_xgb", f"shadow_matched/tpr_fpr{k}", "baseline" if setting == "fixed" else "defences")

def table_size(number=7):
    rows = []
    for n, lab in SIZES:
        for setting in ("fixed", "tuned"):
            rows.append([lab if setting == "fixed" else "", "Fixed" if setting == "fixed" else "Re-tuned",
                         m(size_vals(n, setting, "val_auc")), m(size_vals(n, setting, "nonmember_auc")), m(size_vals(n, setting, "gap")),
                         m(size_vals(n, setting, "threshold/auc")), mci(size_vals(n, setting, "cc_threshold/auc")),
                         mci(size_matched(n, setting)), m(size_tpr(n, setting, "1"), 2, pct=True), m(size_tpr(n, setting, "0.1"), 2, pct=True)])
    return dict(number=number, caption="XGBoost on Home Credit with different training-set sizes, with fixed baseline settings and re-tuned at each size, mean [95% CI] over five seeds",
                header=[["Member-train records", "Settings", "Val. AUC", "Non-member AUC", "Gap", "Threshold AUC", "Class-cond. threshold AUC", "Shadow AUC (matched)", "Shadow TPR at 1% FPR (%)", "Shadow TPR at 0.1% FPR (%)"]],
                rows=rows, widths=[0.6, 0.55, 0.45, 0.6, 0.42, 0.55, 1.0, 1.0, 0.6, 0.6], size=7.5,
                note="Each subsample is split 40/10/25/25 as in Table 1, so the shadow pool, validation and non-member partitions shrink with the training set. Re-tuned models choose depth and number of trees on member-validation at each size (Table 2). For fixed settings the matched shadows are XGBoost shadows.")

# ---------------------------------------------------------------- Table 8 ablation
ABL = [("XGBoost", "XGBoost baseline (level-wise, depth 6)"), ("XGBoost_lossguide31", "XGBoost, leaf-wise, max 31 leaves"),
       ("LightGBM", "LightGBM as run (31 leaves, min 20 per leaf)"), ("LightGBM_stated", "LightGBM, stated settings"),
       ("LightGBM_63leaves_minchild1", "LightGBM, 63 leaves, min 1 per leaf"), ("EBM", "EBM defaults (14 bags, early stopping)"),
       ("EBM_1bag_ES", "EBM, 1 bag, early stopping"), ("EBM_1bag_noES_2000", "EBM, 1 bag, no early stopping (2,000 rounds)")]
ABL_SETS = [("ablation_Taiwan", "Taiwan Credit"), ("ablation_GMSC", "Give Me Some Credit"), ("ablation_HomeCredit_sub80000", "Home Credit, 80,000-record subsample")]

def table_ablation(number=8):
    rows = []
    for tag, title in ABL_SETS:
        pres = [(k, l) for k, l in ABL if g4(tag, k, "gap")]
        if not pres: continue
        rows.append(["## " + title] + [""] * 6)
        for k, l in pres:
            lv = g4(tag, k, "n_leaves_mean")
            matched = g4(tag, k, "shadow_matched/auc")
            rows.append([l, m(lv, 1) if lv else "-", m(g4(tag, k, "gap")), m(g4(tag, k, "nonmember_auc")), m(g4(tag, k, "threshold/auc")),
                         mci(g4(tag, k, "cc_threshold/auc")), mci(matched) if matched else mci(g4(tag, k, "shadow_xgb/auc")) + "*"])
    return dict(number=number, caption="Ablation of the training recipe, mean [95% CI] over five seeds",
                header=[["Model and change", "Mean leaves per tree", "Gap", "Non-member AUC", "Threshold AUC", "Class-cond. threshold AUC", "Shadow AUC (matched)"]],
                rows=rows, widths=[2.0, 0.55, 0.45, 0.65, 0.6, 1.1, 1.1], size=8,
                note="One setting is changed at a time from the baseline in the first row of each block (XGBoost and LightGBM rows) or from the EBM defaults (EBM rows). * XGBoost shadows, because matched EBM shadows were not run on the Home Credit subsample.")

# ---------------------------------------------------------------- Table 9 defences and controls
DEF = [("XGBoost", "baseline", "XGBoost baseline"), ("rounding_k5", "defences", "Rounding, K = 5"), ("rounding_k10", "defences", "Rounding, K = 10"),
       ("noise_0.02", "defences", "Noise, scale 0.02"), ("noise_0.05", "defences", "Noise, scale 0.05"),
       ("regularised", "defences", "Regularised XGBoost"), ("tuned_xgb", "defences", "Validation-tuned XGBoost"),
       ("LogisticRegression", "baseline", "Logistic regression (control)"), ("LogisticRegression_clip5", "baseline", "Logistic regression, clipped (control)"),
       ("dp_lr_eps1", "defences", "DP logistic regression, eps = 1"), ("dp_lr_eps5", "defences", "DP logistic regression, eps = 5"),
       ("dp_lr_eps10", "defences", "DP logistic regression, eps = 10")]

def d3(ds, mdl, kind, path): return g3(ds, mdl, path, kind)
def d4(ds, mdl, path): return g4(f"main_{ds}", mdl, path)

def table_defences(number=9):
    rows = []
    for ds in ("Taiwan", "GMSC", "HomeCredit"):
        rows.append(["## " + DSN[ds]] + [""] * 6)
        for mdl, kind, lab in DEF:
            rows.append([lab, m(d3(ds, mdl, kind, "val_auc")), m(d4(ds, mdl, "nonmember_auc")), mci(d3(ds, mdl, kind, "threshold/auc")),
                         mci(d4(ds, mdl, "cc_threshold/auc")), mci(d3(ds, mdl, kind, "shadow_matched/auc")),
                         mci(d3(ds, mdl, kind, "shadow_matched/tpr_fpr1"), 2, pct=True)])
    return dict(number=number, caption="Defences and controls on the full datasets, mean [95% CI] over five seeds",
                header=[["Model or defence", "Val. AUC", "Non-member AUC", "Threshold AUC", "Class-cond. threshold AUC", "Matched-shadow AUC", "Matched-shadow TPR at 1% FPR (%)"]],
                rows=rows, widths=[1.75, 0.45, 0.6, 1.0, 1.0, 1.0, 0.85], size=7.5,
                note="Matched shadows apply the same training recipe and output post-processing as the defended model. The differential privacy guarantee (pure epsilon-DP, delta = 0) covers the fitting step given fixed imputation, encoding and scaling, not the whole pipeline. For the private model on Home Credit, the non-member AUC comes from the rerun, whose validation AUC differed from the published value by at most 0.003. Utility costs and attack changes relative to the baseline are given as paired differences in Table 10.")

# ---------------------------------------------------------------- Table 10 paired differences
def paired_vals(ds, mdl, kind, path, src):
    out = []
    for s in SEEDS:
        if src == "v3":
            a = dig(v3(ds, s), f"{kind}/{mdl}/{path}"); b = dig(v3(ds, s), f"baseline/XGBoost/{path}")
        else:
            a = dig(v4(f"main_{ds}", s), f"models/{mdl}/{path}"); b = dig(v4(f"main_{ds}", s), f"models/XGBoost/{path}")
        if a is not None and b is not None: out.append(a - b)
    return out

def table_paired(number=10):
    rows = []
    for ds in ("Taiwan", "GMSC", "HomeCredit"):
        rows.append(["## " + DSN[ds]] + [""] * 5)
        for mdl, kind, lab in DEF[1:7] + DEF[9:]:
            rows.append([lab, mci(paired_vals(ds, mdl, kind, "threshold/auc", "v3"), 4), mci(paired_vals(ds, mdl, kind, "cc_threshold/auc", "v4"), 4),
                         mci(paired_vals(ds, mdl, kind, "shadow_matched/auc", "v3"), 4), mci(paired_vals(ds, mdl, kind, "val_auc", "v3"), 4),
                         mci(paired_vals(ds, mdl, kind, "nonmember_auc", "v4"), 4)])
    return dict(number=number, caption="Paired differences from the XGBoost baseline (defence minus baseline, within each seed), mean [95% CI] over five seeds",
                header=[["Defence", "Threshold AUC", "Class-cond. threshold AUC", "Matched-shadow AUC", "Validation AUC", "Non-member AUC"]],
                rows=rows, widths=[1.2, 1.06, 1.06, 1.06, 1.06, 1.06], size=7,
                note="Negative attack differences mean less leakage; negative validation or non-member differences mean a loss of predictive performance. Intervals that exclude 0 indicate a consistent change across the five splits.")
