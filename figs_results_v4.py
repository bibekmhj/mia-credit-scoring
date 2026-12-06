"""Result figures for the revised manuscript, drawn from the per-seed JSON results (mean and 95% CI over seeds)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import tables_v4 as T

OUT = sys.argv[1] if len(sys.argv) > 1 else "figs/"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "axes.edgecolor": "#444444", "axes.linewidth": 0.8})
CH = "#c0392b"

def mc(v):
    c = T.ci(v)
    return (np.nan, 0) if c is None else (c[0], (c[3] - c[0]) if not np.isnan(c[3]) else 0)

# ---------------- Fig. 3 attack AUC by model, four attacks, dot plot with CIs
ATT = [("Global threshold", "o", "#7f7f7f"), ("Class-cond. threshold", "s", "#e0a030"), ("Shadow (matched)", "^", "#2a6fb0"), ("LiRA (online)", "D", "#b01c30")]
PANELS = [("Taiwan Credit", [("XGBoost", "Taiwan", "Taiwan", "XGBoost", "main_Taiwan", "XGBoost", "lira_Taiwan_K16", "XGBoost"),
                             ("LightGBM", "Taiwan", "Taiwan", "LightGBM", "main_Taiwan", "LightGBM", "lira_Taiwan_K16", "LightGBM"),
                             ("EBM", "Taiwan", "Taiwan", "EBM", "main_Taiwan", "EBM", "lira_Taiwan_K16", "EBM"),
                             ("Logistic reg.", "Taiwan", "Taiwan", "LogisticRegression", "main_Taiwan", "LogisticRegression", "lira_Taiwan_K16", "LR")]),
          ("Give Me Some Credit", [("XGBoost", "GMSC", "GMSC", "XGBoost", "main_GMSC", "XGBoost", "lira_GMSC_K16", "XGBoost"),
                                   ("LightGBM", "GMSC", "GMSC", "LightGBM", "main_GMSC", "LightGBM", "lira_GMSC_K16", "LightGBM"),
                                   ("EBM", "GMSC", "GMSC", "EBM", "main_GMSC", "EBM", None, None),
                                   ("Logistic reg.", "GMSC", "GMSC", "LogisticRegression", "main_GMSC", "LogisticRegression", "lira_GMSC_K16", "LR")]),
          ("Home Credit", [("XGBoost (full)", "HomeCredit", "HomeCredit", "XGBoost", "main_HomeCredit", "XGBoost", "lira_HomeCredit_K16", "XGBoost"),
                           ("LightGBM (full)", "HomeCredit", "HomeCredit", "LightGBM", "main_HomeCredit", "LightGBM", None, None),
                           ("Logistic reg. (full)", "HomeCredit", "HomeCredit", "LogisticRegression", "main_HomeCredit", "LogisticRegression", "lira_HomeCredit_K16", "LR"),
                           ("XGBoost (80k sub.)", "HomeCredit", "HomeCredit_TREES80000", "XGBoost", "ablation_HomeCredit_sub80000", "XGBoost", "lira_HomeCredit_sub80000_K16", "XGBoost"),
                           ("LightGBM (80k sub.)", "HomeCredit", "HomeCredit_TREES80000", "LightGBM", "ablation_HomeCredit_sub80000", "LightGBM", "lira_HomeCredit_sub80000_K16", "LightGBM"),
                           ("EBM (80k sub.)", "HomeCredit", "HomeCredit_EBM80000", "EBM", "ablation_HomeCredit_sub80000", "EBM", None, None)])]
fig, axs = plt.subplots(1, 3, figsize=(6.6, 3.1), sharex=True)
for ax, (title, rows) in zip(axs, PANELS):
    for i, (lab, ds, tag3, m3, tag4, m4, ltag, lm) in enumerate(rows):
        row = (ds, tag3, m3, tag4, m4, lab)
        series = [T.base_metric(row, "threshold/auc"), T.base_metric(row, "cc_threshold/auc"), T.matched_vals(row),
                  T.g4(ltag, lm, "lira_online/auc") if ltag else []]
        for k, ((nm, mk, col), v) in enumerate(zip(ATT, series)):
            if not v: continue
            mu, h = mc(v); y = len(rows) - 1 - i + (k - 1.5) * 0.17
            ax.errorbar(mu, y, xerr=h, fmt=mk, ms=3.6, color=col, mec="#222222", mew=0.3, elinewidth=0.7, capsize=0)
    ax.axvline(0.5, color=CH, ls="--", lw=0.8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=7)
    ax.set_title(title, fontsize=8, loc="left"); ax.set_xlim(0.48, 0.73); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.tick_params(axis="x", labelsize=7)
axs[1].set_xlabel("Attack AUC-ROC (mean and 95% CI over five seeds)")
h = [Line2D([0], [0], marker=mk, ls="", color=c, mec="#222222", mew=0.3, ms=4.5) for _, mk, c in ATT] + [Line2D([0], [0], color=CH, ls="--", lw=0.8)]
fig.legend(h, [a[0] for a in ATT] + ["Chance (0.5)"], loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(OUT + "fig3_attack_auc.png", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig. 4 (a) gap vs class-conditional threshold AUC for the nine pairs, (b) size series
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
ax = axs[0]
mcol = {"XGBoost": "#2a6fb0", "LightGBM": "#7b5ea7", "EBM": "#e0a030"}; mk = {"Taiwan": "o", "GMSC": "s", "HomeCredit": "^"}
nine = [r for r in T.BASE_ROWS if r[4] in mcol and not (r[0] == "HomeCredit" and "80,000" in r[5] and r[4] != "EBM")]
for r in nine:
    gx, gxh = mc(T.base_metric(r, "gap")); gy, gyh = mc(T.base_metric(r, "cc_threshold/auc"))
    ax.errorbar(gx, gy, xerr=gxh, yerr=gyh, fmt=mk[r[0]], ms=4.5, color=mcol[r[4]], mec="#222222", mew=0.4, ecolor="#888888", elinewidth=0.6)
ax.axhline(0.5, color=CH, ls="--", lw=0.8); ax.set_xlabel("Train-validation AUC gap"); ax.set_ylabel("Class-cond. threshold attack AUC")
ax.set_title("(a) Baselines, nine dataset-model pairs", fontsize=8, loc="left")
h1 = [Line2D([0], [0], marker="o", ls="", color=c, mec="#222222", ms=4.5) for c in mcol.values()]
h2 = [Line2D([0], [0], marker=v, ls="", color="#bbbbbb", mec="#222222", ms=4.5) for v in mk.values()]
ax.legend(h1 + h2, list(mcol) + ["Taiwan", "GMSC", "Home Credit"], fontsize=6.5, frameon=False, loc="upper left", ncol=2)
ax = axs[1]
xs = [8000, 16000, 32000, 64000, 123004]
for setting, col, mkr in (("fixed", "#2a6fb0", "o"), ("tuned", "#2fa37a", "s")):
    for path, ls in (("cc_threshold/auc", "-"), ("shadow", ":")):
        ys = []
        for n, _ in T.SIZES:
            v = T.size_matched(n, setting) if path == "shadow" else T.size_vals(n, setting, path)
            ys.append(mc(v))
        ax.errorbar(xs, [y for y, _ in ys], yerr=[e for _, e in ys], fmt=mkr, ls=ls, ms=3.5, color=col, mec="#222222", mew=0.3, lw=0.9, elinewidth=0.6, capsize=0)
ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels(["8k", "16k", "32k", "64k", "123k"])
ax.axhline(0.5, color=CH, ls="--", lw=0.8); ax.set_xlabel("Member-train records (Home Credit, XGBoost)"); ax.set_ylabel("Attack AUC-ROC")
ax.set_title("(b) Training-set size, fixed and re-tuned", fontsize=8, loc="left")
h = [Line2D([0], [0], color="#2a6fb0", marker="o", ms=3.5, lw=0.9), Line2D([0], [0], color="#2fa37a", marker="s", ms=3.5, lw=0.9),
     Line2D([0], [0], color="#555555", ls="-", lw=0.9), Line2D([0], [0], color="#555555", ls=":", lw=0.9)]
ax.legend(h, ["Fixed settings", "Re-tuned", "Class-cond. threshold", "Shadow (matched)"], fontsize=6.5, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(OUT + "fig4_gap_size.png", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig. 5 defences: utility change on non-members vs stronger attack (paired), per dataset markers
names = {"rounding_k5": "Rounding K=5", "rounding_k10": "Rounding K=10", "noise_0.02": "Noise 0.02", "noise_0.05": "Noise 0.05",
         "regularised": "Regularised XGBoost", "tuned_xgb": "Tuned XGBoost", "dp_lr_eps1": "DP-LR eps=1", "dp_lr_eps5": "DP-LR eps=5",
         "dp_lr_eps10": "DP-LR eps=10", "LogisticRegression": "LR (control)", "LogisticRegression_clip5": "LR clipped (control)"}
dcol = {"Rounding K=5": "#8fd0b8", "Rounding K=10": "#2fa37a", "Noise 0.02": "#f0b43c", "Noise 0.05": "#e07b17", "Regularised XGBoost": "#2a6fb0",
        "Tuned XGBoost": "#7fb2e0", "DP-LR eps=1": "#e06070", "DP-LR eps=5": "#b01c30", "DP-LR eps=10": "#6d0f1e", "LR (control)": "#ffffff", "LR clipped (control)": "#9a9a9a"}
dsm = {"Taiwan": "o", "GMSC": "s", "HomeCredit": "^"}; dsn = {"Taiwan": "Taiwan Credit", "GMSC": "Give Me Some Credit", "HomeCredit": "Home Credit"}
fig, ax = plt.subplots(figsize=(6.4, 3.9))
for ds in dsm:
    for k, lab in names.items():
        kind = "baseline" if k.startswith("Logistic") else "defences"
        cost = [-x for x in T.paired_vals(ds, k, kind, "nonmember_auc", "v4")]
        # stronger of the three single-query attacks, per seed
        thr = T.g3(ds, k, "threshold/auc", kind); sh = T.g3(ds, k, "shadow_matched/auc", kind); cc = T.d4(ds, k, "cc_threshold/auc")
        if not (cost and thr and sh and cc): continue
        best = max((thr, sh, cc), key=lambda v: np.mean(v))   # attack with the highest mean AUC for this model
        cx, cxh = mc(cost); by, byh = mc(best)
        ax.errorbar(cx, by, xerr=cxh, yerr=byh, fmt=dsm[ds], ms=5, color=dcol[lab], mec="#222222", mew=0.6, ecolor="#999999", elinewidth=0.6, zorder=3)
    b = max((T.g3(ds, "XGBoost", "threshold/auc"), T.g3(ds, "XGBoost", "shadow_matched/auc"), T.d4(ds, "XGBoost", "cc_threshold/auc")), key=lambda v: np.mean(v) if v else 0)
    if b:
        by, byh = mc(b); ax.errorbar(0, by, yerr=byh, fmt=dsm[ds], ms=6, color="#000000", mec="#000000", zorder=4)
ax.axhline(0.5, color=CH, ls="--", lw=0.8); ax.axvline(0, color="#bbbbbb", lw=0.6)
ax.set_xlabel("Loss of non-member AUC relative to the XGBoost baseline (paired)"); ax.set_ylabel("AUC-ROC of the strongest single-query attack")
h1 = [Line2D([0], [0], marker=v, ls="", color="#dddddd", mec="#222222", ms=5) for v in dsm.values()] + [Line2D([0], [0], marker="o", ls="", color="#000000", ms=5)]
l1 = ax.legend(h1, list(dsn.values()) + ["XGBoost baseline"], title="Dataset", fontsize=7, title_fontsize=7.5, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.55)); ax.add_artist(l1)
h2 = [Line2D([0], [0], marker="o", ls="", color=c, mec="#222222", ms=5) for c in dcol.values()]
ax.legend(h2, list(dcol), title="Defence or control", fontsize=6.8, title_fontsize=7.5, frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.02))
fig.tight_layout(); fig.savefig(OUT + "fig5_defences.png", bbox_inches="tight"); plt.close(fig)
print("figures written")
