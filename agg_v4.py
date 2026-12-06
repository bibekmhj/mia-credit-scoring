"""Summarise the v4 revision results (results/v4) together with the v3 per-seed results (results/v3).
Writes CSV summary tables to results/summary_v4/. Every number in the revised manuscript comes from these files."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
V3, V4 = os.path.join(ROOT, "results", "v3"), os.path.join(ROOT, "results", "v4")
OUT = os.path.join(ROOT, "results", "summary_v4"); os.makedirs(OUT, exist_ok=True)
SEEDS = [42, 43, 44, 45, 46]

def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]; n = len(v)
    if n == 0: return dict(mean=np.nan, sd=np.nan, lo=np.nan, hi=np.nan, n=0)
    m = v.mean(); sd = v.std(ddof=1) if n > 1 else np.nan
    h = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
    return dict(mean=m, sd=sd, lo=m - h, hi=m + h, n=n)

def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict): out.update(flat(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool): out[f"{prefix}{k}"] = float(v)
    return out

def load(pattern):
    rows = []
    for f in sorted(glob.glob(os.path.join(V4, pattern))):
        R = json.load(open(f))
        for name, a in R["models"].items():
            rows.append({"file": os.path.basename(f), "dataset": R["dataset"], "seed": R["seed"], "model": name, **flat(a)})
    return pd.DataFrame(rows)

def summarise(df, keys=("dataset", "model")):
    out = []
    for key, g in df.groupby(list(keys), sort=False):
        r = dict(zip(keys, key)); r["n_seeds"] = g.seed.nunique()
        for c in df.columns:
            if c in keys or c in ("seed", "file") or df[c].dtype == object: continue
            s = ci(g[c].values); r[c] = s["mean"]; r[c + "_sd"] = s["sd"]; r[c + "_lo"] = s["lo"]; r[c + "_hi"] = s["hi"]
        out.append(r)
    return pd.DataFrame(out)

def paired(df, base, metric_cols, keys=("dataset",)):
    """Per seed: model minus base, then mean and 95% t interval."""
    out = []
    for ds, g in df.groupby(list(keys), sort=False):
        b = g[g.model == base].set_index("seed")
        for m, gm in g[g.model != base].groupby("model", sort=False):
            gm = gm.set_index("seed"); r = {"dataset": ds[0] if isinstance(ds, tuple) else ds, "model": m, "base": base}
            for c in metric_cols:
                if c in gm and c in b:
                    s = ci((gm[c] - b[c]).dropna().values); r[c] = s["mean"]; r[c + "_lo"] = s["lo"]; r[c + "_hi"] = s["hi"]
            out.append(r)
    return pd.DataFrame(out)

summ = {}
for task in ("main", "ablation", "size", "lira"):
    df = load(f"{task}_*.json")
    if df.empty: continue
    df.to_csv(os.path.join(OUT, f"{task}_by_seed.csv"), index=False)
    S = summarise(df); S.to_csv(os.path.join(OUT, f"{task}_summary.csv"), index=False); summ[task] = (df, S)
    print(f"{task}: {len(df)} rows, datasets {sorted(df.dataset.unique())}, seeds per dataset {df.groupby('dataset').seed.nunique().to_dict()}")

M = ["val_auc", "nonmember_auc", "threshold.auc", "shadow_matched.auc", "cc_threshold.auc", "shadow_xgb.auc"]
if "main" in summ:
    df = summ["main"][0]
    paired(df, "XGBoost", M).to_csv(os.path.join(OUT, "main_paired_vs_xgb.csv"), index=False)
    paired(df, "LogisticRegression_clip5", M).to_csv(os.path.join(OUT, "main_paired_vs_lrclip.csv"), index=False)
    chk = []
    for f in sorted(glob.glob(os.path.join(V4, "main_*.json"))):
        R = json.load(open(f))
        for k, v in R["check"].items(): chk.append({"file": os.path.basename(f), "model": k, **v})
        inf = R["info"]; d = {"file": os.path.basename(f), "dataset": R["dataset"], "seed": R["seed"]}
        d.update(flat({k: v for k, v in inf.items() if k.startswith(("dup", "ties", "tuned"))}))
        summ.setdefault("_info", []).append(d)
    C = pd.DataFrame(chk); C.to_csv(os.path.join(OUT, "main_reproduction_check.csv"), index=False)
    print("reproduction check: max |train diff| %.2e, max |val diff| %.2e, max |thr diff| %.2e"
          % (C.train_diff.abs().max(), C.val_diff.abs().max(), C.thr_diff.abs().max()))
    pd.DataFrame(summ["_info"]).to_csv(os.path.join(OUT, "main_info.csv"), index=False)
if "ablation" in summ:
    paired(summ["ablation"][0], "XGBoost", M + ["gap"]).to_csv(os.path.join(OUT, "ablation_paired_vs_xgb.csv"), index=False)
    paired(summ["ablation"][0], "EBM", M + ["gap"]).to_csv(os.path.join(OUT, "ablation_paired_vs_ebm.csv"), index=False)
if "size" in summ:
    paired(summ["size"][0], "XGBoost", M + ["gap"]).to_csv(os.path.join(OUT, "size_paired_tuned_vs_xgb.csv"), index=False)
