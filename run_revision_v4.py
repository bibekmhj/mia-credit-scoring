"""
Revision analyses (version 4) for the Discover Artificial Intelligence major revision.

This script does not change any version 3 result. It retrains the version 3 models with the same
seeds, splits and library versions, checks that train and validation AUC match results/v3, and adds:

  main      non-member AUC for every model, defence and control (R2.9); class-conditional threshold
            attack (R2.11); LightGBM with the settings stated in the first manuscript, reg_lambda = 1
            and subsample_freq = 1 (R2.2); same-class (matched) shadows for LightGBM and EBM (R2.12);
            duplicate sensitivity for the XGBoost baseline (R2.10)
  ablation  tree-growth and EBM ablation (R1.4, R2.12)
  size      validation-tuned XGBoost at each Home Credit sample size (R2.13)
  lira      likelihood-ratio attack with reference models of the same size as the target (R2.11)

Usage
  python run_revision_v4.py --task main --datasets Taiwan --seeds 42 43 44 45 46
  python run_revision_v4.py --task lira --datasets Taiwan --models XGBoost LR --ref 16
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from interpret.glassbox import ExplainableBoostingClassifier

import run_experiments_v3 as v3
from run_experiments_v3 import (LOADERS, prepare, make_xgb, make_lgb, XGBFactory, LRModel, DPLRModel, Factory,
                                post_round, post_noise, released, metrics, build_meta, attack_all, NJOBS)

V3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "v3")


# --------------------------------------------------------------------------- models added in v4
def make_lgb_stated(seed, num_leaves=31, min_child_samples=20):
    """LightGBM with the settings the first manuscript described: L2 penalty 1.0 and row subsampling active."""
    return lgb.LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=1.0, num_leaves=num_leaves,
                              min_child_samples=min_child_samples, random_state=seed, verbose=-1, n_jobs=NJOBS)

def make_lgb_big(seed):
    """LightGBM as run in v3 but with more leaves and no minimum leaf count (capacity close to XGBoost depth 6)."""
    return lgb.LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                              num_leaves=63, min_child_samples=1, min_child_weight=1e-3, random_state=seed,
                              verbose=-1, n_jobs=NJOBS)

def make_xgb_lossguide(seed):
    """XGBoost baseline but grown leaf-wise and capped at 31 leaves per tree, like LightGBM defaults."""
    return xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                             reg_lambda=1.0, grow_policy="lossguide", max_leaves=31, tree_method="hist",
                             eval_metric="auc", random_state=seed, verbosity=0, n_jobs=NJOBS)

def make_ebm(seed, **kw):
    return ExplainableBoostingClassifier(random_state=seed, n_jobs=NJOBS, **kw)

class Fac:
    """Factory: maker(seed) -> unfitted estimator with fit/predict_proba."""
    def __init__(self, maker): self.maker = maker
    def __call__(self, X, y, seed):
        m = self.maker(seed); m.fit(X, y); return m

def tune_xgb(D, seed):
    """Same procedure as v3: depth in (3, 4, 6) chosen on member-validation, trees by early stopping (max 400)."""
    best = None
    for depth in (3, 4, 6):
        m = xgb.XGBClassifier(n_estimators=400, max_depth=depth, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                              eval_metric="auc", early_stopping_rounds=30, random_state=seed, verbosity=0, n_jobs=NJOBS)
        m.fit(D["Xmt"], D["ymt"], eval_set=[(D["Xmv"], D["ymv"])], verbose=False)
        if best is None or m.best_score > best[0]: best = (m.best_score, depth, m.best_iteration + 1)
    return best[1], best[2]


# --------------------------------------------------------------------------- attacks added in v4
def cc_threshold(model, post, D, seed):
    """Class-conditional threshold attack. The attacker queries the released model with its own population
    records (the shadow pool, which are non-members) and uses, for each class separately, the empirical
    distribution of p[y] as the reference. A candidate's score is its percentile within its own class."""
    ps = released(model, D["Xsp"], post, seed + 6)
    ref = {c: np.sort(ps[D["ysp"] == c, c]) for c in (0, 1)}
    def score(X, y, s2):
        p = released(model, X, post, s2); s = p[np.arange(len(y)), y]; out = np.empty(len(y))
        for c in (0, 1):
            r = ref[c]; k = y == c
            lo = np.searchsorted(r, s[k], side="left"); hi = np.searchsorted(r, s[k], side="right")
            out[k] = (lo + hi) / 2.0 / max(len(r), 1)
        return out
    return metrics(score(D["Xmt"], D["ymt"], seed + 1), score(D["Xnm"], D["ynm"], seed + 2))

def nonmember_auc(model, post, D, seed):
    return float(roc_auc_score(D["ynm"], released(model, D["Xnm"], post, seed + 4)[:, 1]))

def record(name, model, post, D, seed, store, meta_xgb=None, meta_matched=None, cc=True):
    tr = float(roc_auc_score(D["ymt"], model.predict_proba(D["Xmt"])[:, 1]))
    va = float(roc_auc_score(D["ymv"], released(model, D["Xmv"], post, seed + 3)[:, 1]))
    r = {"train_auc": tr, "val_auc": va, "gap": tr - va, "nonmember_auc": nonmember_auc(model, post, D, seed)}
    r.update(attack_all(model, post, D, meta_xgb, meta_matched, seed))
    if cc: r["cc_threshold"] = cc_threshold(model, post, D, seed)
    store[name] = r
    return r


# --------------------------------------------------------------------------- duplicates
def straddling_records(X, y, sp):
    """Indices (into the full data) of member-train and non-member records that have an exact duplicate
    (all features and the label) in the other partition."""
    df = pd.DataFrame(X).fillna(-9.87654321e300); df["_y"] = y
    key = pd.util.hash_pandas_object(df, index=False).values
    mt_keys, nm_keys = set(key[sp["mt"]]), set(key[sp["nm"]])
    both = mt_keys & nm_keys
    return np.array([i for i in sp["mt"] if key[i] in both], int), np.array([i for i in sp["nm"] if key[i] in both], int), len(both)


# --------------------------------------------------------------------------- tasks
def task_main(ds, X, y, seed, log):
    D = v3.prepare(X, y, seed); t0 = time.time(); R = {"seed": seed, "dataset": ds, "models": {}, "check": {}, "info": {}}
    ref = json.load(open(os.path.join(V3, f"{ds}_seed{seed}.json")))
    S = R["models"]
    meta_xgb = build_meta(XGBFactory(), D["Xsp"], D["ysp"], seed)
    def chk(name, kind, v3name=None):
        a, b = S[name], ref[kind][v3name or name]
        R["check"][name] = {"train_diff": a["train_auc"] - b["train_auc"], "val_diff": a["val_auc"] - b["val_auc"],
                            "thr_diff": a["threshold"]["auc"] - b["threshold"]["auc"]}
        log(f"    {name:24s} val={a['val_auc']:.4f} nm={a['nonmember_auc']:.4f} thr={a['threshold']['auc']:.4f} "
            f"cc={a['cc_threshold']['auc']:.4f} dval={R['check'][name]['val_diff']:+.1e} [{time.time()-t0:.0f}s]")

    xg = make_xgb(seed); xg.fit(D["Xmt"], D["ymt"]); record("XGBoost", xg, None, D, seed, S, meta_xgb, meta_xgb); chk("XGBoost", "baseline")
    lg = make_lgb(seed); lg.fit(D["Xmt"], D["ymt"])
    record("LightGBM", lg, None, D, seed, S, meta_xgb, build_meta(Fac(make_lgb), D["Xsp"], D["ysp"], seed)); chk("LightGBM", "baseline")
    ls = make_lgb_stated(seed); ls.fit(D["Xmt"], D["ymt"])
    record("LightGBM_stated", ls, None, D, seed, S, meta_xgb, build_meta(Fac(make_lgb_stated), D["Xsp"], D["ysp"], seed))
    log(f"    LightGBM_stated          val={S['LightGBM_stated']['val_auc']:.4f} gap={S['LightGBM_stated']['gap']:.4f} "
        f"matched={S['LightGBM_stated']['shadow_matched']['auc']:.4f}")
    lr = LRModel(seed).fit(D["Xmt"], D["ymt"]); record("LogisticRegression", lr, None, D, seed, S); chk("LogisticRegression", "baseline")
    lrc = LRModel(seed, clip=5.0).fit(D["Xmt"], D["ymt"]); record("LogisticRegression_clip5", lrc, None, D, seed, S); chk("LogisticRegression_clip5", "baseline")
    if ds != "HomeCredit":
        eb = make_ebm(seed).fit(D["Xmt"], D["ymt"])
        record("EBM", eb, None, D, seed, S, meta_xgb, build_meta(Fac(make_ebm), D["Xsp"], D["ysp"], seed)); chk("EBM", "baseline")
        R["info"]["ebm_params"] = {k: v for k, v in eb.get_params().items() if k not in ("callback",)}
    for k in (5, 10):
        record(f"rounding_k{k}", xg, post_round(k), D, seed, S); chk(f"rounding_k{k}", "defences")
    for s in (0.02, 0.05):
        record(f"noise_{s}", xg, post_noise(s), D, seed, S); chk(f"noise_{s}", "defences")
    rm = XGBFactory(n_est=100, depth=3, lam=10.0)(D["Xmt"], D["ymt"], seed); record("regularised", rm, None, D, seed, S); chk("regularised", "defences")
    bd, bn = tune_xgb(D, seed); R["info"]["tuned_xgb"] = {"depth": bd, "n_estimators": bn}
    tm = XGBFactory(n_est=bn, depth=bd)(D["Xmt"], D["ymt"], seed); record("tuned_xgb", tm, None, D, seed, S); chk("tuned_xgb", "defences")
    for eps in (1.0, 5.0, 10.0):
        dm = Factory(DPLRModel, eps=eps)(D["Xmt"], D["ymt"], seed); nm = f"dp_lr_eps{int(eps)}"
        record(nm, dm, None, D, seed, S); chk(nm, "defences")
    # tied scores created by clipping and rounding: share of non-member records whose released p1 is exactly 0 or 1
    for nm_, post in (("noise_0.02", post_noise(0.02)), ("noise_0.05", post_noise(0.05)), ("rounding_k5", post_round(5)), ("rounding_k10", post_round(10))):
        p1 = released(xg, D["Xnm"], post, seed + 2)[:, 1]
        R["info"][f"ties_{nm_}"] = {"frac_p1_eq0": float((p1 == 0).mean()), "frac_p1_eq1": float((p1 == 1).mean()),
                                    "n_distinct": int(len(np.unique(p1)))}
    # duplicates: sensitivity of the XGBoost baseline attacks to records duplicated across member-train and non-member
    sp = v3.mia_split(len(y), seed)
    mt_dup, nm_dup, n_groups = straddling_records(X, y, sp)
    R["info"]["dup_straddling"] = {"groups": n_groups, "member_records": len(mt_dup), "nonmember_records": len(nm_dup)}
    if len(mt_dup) or len(nm_dup):
        keep_m = ~np.isin(sp["mt"], mt_dup); keep_n = ~np.isin(sp["nm"], nm_dup)
        D2 = dict(D); D2.update(Xmt=D["Xmt"][keep_m], ymt=D["ymt"][keep_m], Xnm=D["Xnm"][keep_n], ynm=D["ynm"][keep_n])
        R["info"]["dup_sensitivity_xgb"] = attack_all(xg, None, D2, meta_xgb, None, seed)
    R["info"]["seconds"] = time.time() - t0
    return R

def task_ablation(ds, X, y, seed, log, ebm_noes=True):
    D = v3.prepare(X, y, seed); t0 = time.time(); R = {"seed": seed, "dataset": ds, "models": {}, "info": {}}; S = R["models"]
    meta_xgb = build_meta(XGBFactory(), D["Xsp"], D["ysp"], seed)
    def run(name, maker, matched=True):
        m = maker(seed); m.fit(D["Xmt"], D["ymt"])
        mm = build_meta(Fac(maker), D["Xsp"], D["ysp"], seed) if matched else None
        r = record(name, m, None, D, seed, S, meta_xgb, mm)
        if hasattr(m, "booster_"): r["n_leaves_mean"] = float(np.mean([t["num_leaves"] for t in m.booster_.dump_model()["tree_info"]]))
        if hasattr(m, "get_booster"):
            df = m.get_booster().trees_to_dataframe(); r["n_leaves_mean"] = float((df.Feature == "Leaf").groupby(df.Tree).sum().mean())
        log(f"    {name:22s} gap={r['gap']:.4f} val={r['val_auc']:.4f} thr={r['threshold']['auc']:.4f} "
            f"xgbS={r['shadow_xgb']['auc']:.4f} matched={r.get('shadow_matched',{}).get('auc',float('nan')):.4f} "
            f"leaves={r.get('n_leaves_mean',float('nan')):.1f} [{time.time()-t0:.0f}s]")
    run("XGBoost", lambda s: make_xgb(s))
    run("XGBoost_lossguide31", make_xgb_lossguide)
    run("LightGBM", make_lgb)
    run("LightGBM_stated", make_lgb_stated)
    run("LightGBM_63leaves_minchild1", make_lgb_big)
    big = ds.startswith("HomeCredit")
    run("EBM", lambda s: make_ebm(s), matched=not big)
    run("EBM_1bag_ES", lambda s: make_ebm(s, outer_bags=1), matched=not big)
    if ebm_noes and not big:
        run("EBM_1bag_noES_2000", lambda s: make_ebm(s, outer_bags=1, validation_size=0, max_rounds=2000), matched=True)
    R["info"]["seconds"] = time.time() - t0
    return R

def task_size(ds, X, y, seed, log):
    D = v3.prepare(X, y, seed); t0 = time.time(); R = {"seed": seed, "dataset": ds, "models": {}, "info": {}}; S = R["models"]
    meta_xgb = build_meta(XGBFactory(), D["Xsp"], D["ysp"], seed)
    xg = make_xgb(seed); xg.fit(D["Xmt"], D["ymt"]); record("XGBoost", xg, None, D, seed, S, meta_xgb, meta_xgb)
    bd, bn = tune_xgb(D, seed); R["info"]["tuned_xgb"] = {"depth": bd, "n_estimators": bn}
    tuned = XGBFactory(n_est=bn, depth=bd); tm = tuned(D["Xmt"], D["ymt"], seed)
    record("tuned_xgb", tm, None, D, seed, S, meta_xgb, build_meta(tuned, D["Xsp"], D["ysp"], seed))
    for k in S: log(f"    {k:12s} val={S[k]['val_auc']:.4f} nm={S[k]['nonmember_auc']:.4f} gap={S[k]['gap']:.4f} "
                    f"thr={S[k]['threshold']['auc']:.4f} matched={S[k]['shadow_matched']['auc']:.4f} [{time.time()-t0:.0f}s]")
    R["info"]["seconds"] = time.time() - t0
    return R


# --------------------------------------------------------------------------- likelihood-ratio attack
def logit_conf(p, y):
    q = np.clip(p[np.arange(len(y)), y], 1e-7, 1 - 1e-7)
    return np.log(q) - np.log(1 - q)

def task_lira(ds, X, y, seed, log, models, K):
    """Online likelihood-ratio attack (Carlini et al. 2022) with K reference models per model type.
    Each reference model is trained on a random sample, of the same size as the target's training set, drawn
    from member-train + non-member + shadow pool, so each candidate record is in about 44% of the reference
    models. This assumes an attacker who can train models on the candidate records, which is stronger than the
    black-box threat model of the shadow attack; it is used as an audit-strength test. The offline variant uses
    only the reference models that did not see the record."""
    D = v3.prepare(X, y, seed); t0 = time.time(); R = {"seed": seed, "dataset": ds, "K": K, "models": {}, "info": {}}
    PX = np.vstack([D["Xmt"], D["Xnm"], D["Xsp"]]); Py = np.r_[D["ymt"], D["ynm"], D["ysp"]]
    nmt, nnm = len(D["ymt"]), len(D["ynm"]); nc = nmt + nnm; m = nmt
    rng = np.random.default_rng(seed + 5000); subsets = [rng.choice(len(Py), m, replace=False) for _ in range(K)]
    v3info = json.load(open(os.path.join(V3, f"{ds}_seed{seed}.json")))["info"] if os.path.exists(os.path.join(V3, f"{ds}_seed{seed}.json")) else {}
    for name in models:
        if name == "XGBoost": fac = XGBFactory()
        elif name == "LightGBM": fac = Fac(make_lgb)
        elif name == "LR": fac = Factory(LRModel)
        elif name == "DPLR_eps5": fac = Factory(DPLRModel, eps=5.0)
        elif name == "regularised": fac = XGBFactory(n_est=100, depth=3, lam=10.0)
        elif name == "EBM": fac = Fac(make_ebm)
        elif name == "tuned_xgb":
            t = v3info.get("tuned_xgb") or dict(zip(("depth", "n_estimators"), tune_xgb(D, seed)))
            fac = XGBFactory(n_est=t["n_estimators"], depth=t["depth"])
        else: raise ValueError(name)
        target = fac(D["Xmt"], D["ymt"], seed)
        phi_t = logit_conf(target.predict_proba(PX[:nc]), Py[:nc])
        phis = np.zeros((K, nc)); inm = np.zeros((K, nc), bool)
        for k, idx in enumerate(subsets):
            rm = fac(PX[idx], Py[idx], seed + 7000 + k)
            phis[k] = logit_conf(rm.predict_proba(PX[:nc]), Py[:nc]); inm[k, idx[idx < nc]] = True
        n_in = inm.sum(0); n_out = K - n_in
        mu_in = np.where(n_in > 0, (phis * inm).sum(0) / np.maximum(n_in, 1), np.nan)
        mu_out = np.where(n_out > 0, (phis * ~inm).sum(0) / np.maximum(n_out, 1), np.nan)
        shift = np.nanmean(mu_in - mu_out)
        mu_in = np.where(np.isnan(mu_in), mu_out + shift, mu_in); mu_out = np.where(np.isnan(mu_out), mu_in - shift, mu_out)
        sd_in = np.std((phis - mu_in)[inm]); sd_out = np.std((phis - mu_out)[~inm])
        on = stats.norm.logpdf(phi_t, mu_in, sd_in) - stats.norm.logpdf(phi_t, mu_out, sd_out)
        off = (phi_t - mu_out) / sd_out
        tr = float(roc_auc_score(D["ymt"], target.predict_proba(D["Xmt"])[:, 1]))
        va = float(roc_auc_score(D["ymv"], target.predict_proba(D["Xmv"])[:, 1]))
        R["models"][name] = {"train_auc": tr, "val_auc": va, "gap": tr - va,
                             "lira_online": metrics(on[:nmt], on[nmt:]), "lira_offline": metrics(off[:nmt], off[nmt:]),
                             "mean_n_in": float(n_in.mean()), "sd_in": float(sd_in), "sd_out": float(sd_out)}
        a = R["models"][name]
        log(f"    {name:12s} gap={a['gap']:.4f} online AUC={a['lira_online']['auc']:.4f} TPR@1%={a['lira_online']['tpr_fpr1']*100:.2f}% "
            f"TPR@0.1%={a['lira_online']['tpr_fpr0.1']*100:.2f}% offline AUC={a['lira_offline']['auc']:.4f} [{time.time()-t0:.0f}s]")
    R["info"]["seconds"] = time.time() - t0
    return R


# --------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["main", "ablation", "size", "lira"])
    ap.add_argument("--data-dir", default="data"); ap.add_argument("--out", default="results/v4")
    ap.add_argument("--datasets", nargs="+", default=["Taiwan"]); ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--subsample", type=int, default=0, help="random subsample of this size, drawn as in v3 (seed + 1)")
    ap.add_argument("--models", nargs="+", default=["XGBoost"]); ap.add_argument("--ref", type=int, default=16)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for ds in a.datasets:
        X, y = LOADERS[ds](a.data_dir)
        print(f"\n=== {a.task} {ds} n={len(y)} subsample={a.subsample}", flush=True)
        for seed in a.seeds:
            tag = f"{a.task}_{ds}" + (f"_sub{a.subsample}" if a.subsample else "") + (f"_K{a.ref}" if a.task == "lira" else "")
            fn = os.path.join(a.out, f"{tag}_seed{seed}.json")
            if os.path.exists(fn): print("  skip", fn); continue
            print(f"  seed {seed}", flush=True); log = lambda s: print(s, flush=True)
            Xs, ys, dsn = X, y, ds
            if a.subsample:
                sub = np.random.default_rng(seed + 1).choice(len(y), a.subsample, replace=False); Xs, ys = X[sub], y[sub]
                dsn = f"{ds}_TREES{a.subsample}"
            if a.task == "main": R = task_main(ds, Xs, ys, seed, log)
            elif a.task == "ablation": R = task_ablation(dsn, Xs, ys, seed, log)
            elif a.task == "size": R = task_size(dsn, Xs, ys, seed, log)
            else: R = task_lira(dsn, Xs, ys, seed, log, a.models, a.ref)
            R["subsample"] = a.subsample
            json.dump(R, open(fn, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

if __name__ == "__main__":
    main()
