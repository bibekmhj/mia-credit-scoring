"""Conceptual figures for the revised manuscript (no results are shown)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "savefig.dpi": 300})
INK, INK2 = "#1b1b1b", "#555555"
OUT = sys.argv[1] if len(sys.argv) > 1 else "figs/"

def box(ax, x, y, w, h, t, fc="#eef3fb", ec=INK2, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.25)

def arrow(ax, x1, y1, x2, y2, label=None, lx=0, ly=1.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color=INK2, lw=0.9))
    if label: ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center", va="bottom", fontsize=7.5, color=INK2)

# Fig. 1 threat model: owner on the left, adversary (with its own shadow pipeline) on the right
OWN, ADV = "#dbe9f6", "#f6dcdc"
fig, ax = plt.subplots(figsize=(6.6, 3.9)); ax.axis("off"); ax.set_xlim(0, 121); ax.set_ylim(-2, 64)
ax.text(22, 61, "Model owner (lender)", ha="center", fontsize=8.5, fontweight="bold", color="#1f5f99")
ax.text(84, 61, "Adversary", ha="center", fontsize=8.5, fontweight="bold", color="#a02020")
ax.plot([45.5, 45.5], [0, 59], color="#999999", lw=0.8, ls="--")
W, H = 19, 13; fs = 7.5
box(ax, 1, 42, 16, H, "Member-train\nrecords", fc=OWN, fs=fs)
box(ax, 24, 42, W, H, "Credit scoring\nmodel (target)", fc=OWN, fs=fs)
box(ax, 24, 22, W, H, "Query interface\nreturns p0, p1", fc=OWN, fs=fs)
arrow(ax, 17.6, 48.5, 23.4, 48.5, "trains", ly=0.8)
arrow(ax, 33.5, 41.4, 33.5, 35.6)
ax.text(32, 37.5, "serves", ha="right", fontsize=7, color=INK2)
box(ax, 49, 42, W + 2, H, "Target record\n(features and\ntrue outcome)", fc=ADV, fs=fs)
box(ax, 49, 22, W + 2, H, "Released\nprobabilities", fc=ADV, fs=fs)
arrow(ax, 48.4, 45, 43.6, 32.5)
ax.text(47.8, 37, "query", ha="left", fontsize=7, color=INK2)
arrow(ax, 43.6, 25, 48.4, 25)
box(ax, 75, 42, W, H, "Own pool of\nlabelled records", fc=ADV, fs=fs)
box(ax, 99, 42, W + 1, H, "Shadow models\n(4, matched\nor XGBoost)", fc=ADV, fs=fs)
arrow(ax, 94.6, 48.5, 98.4, 48.5)
ax.text(96.5, 55.6, "trains", ha="center", fontsize=7, color=INK2)
box(ax, 75, 22, W, H, "Meta-classifier\n(logistic reg.,\n5 features)", fc=ADV, fs=fs)
arrow(ax, 70.6, 28.5, 74.4, 28.5)
arrow(ax, 108, 41.4, 94.6, 32, "outputs on in\nand out records", lx=10, ly=-3)
box(ax, 75, 2, W, 11, "Membership\ndecision", fc=ADV, fs=fs)
arrow(ax, 84.5, 21.4, 84.5, 13.6)
ax.text(60.5, -2, "Threshold attacks score the released probabilities directly. LiRA replaces the meta-classifier with reference models.",
        ha="center", fontsize=6.8, color=INK2)
fig.savefig(OUT + "fig1_threat_model.png", bbox_inches="tight"); plt.close(fig)

# Fig. 2 workflow
fig, ax = plt.subplots(figsize=(6.6, 3.5)); ax.axis("off"); ax.set_xlim(0, 106); ax.set_ylim(0, 58)
for x, t in ((42, "Models"), (63, "Attacks"), (82, "Metrics"), (99, "Analysis")):
    ax.text(x, 56, t, ha="center", fontsize=8, color=INK2, fontweight="bold")
box(ax, 0.5, 23, 13, 12, "Three public\ncredit\ndatasets", fs=6.8)
box(ax, 17, 23, 13, 12, "Split per seed\n40/10/25/25%\n(5 seeds)", fs=6.8)
box(ax, 35, 40, 14, 10, "Boosted\nbaselines and\nLR controls", fs=6.8)
box(ax, 35, 25, 14, 10, "Defences\n(output, model,\nDP-LR)", fs=6.8)
box(ax, 35, 9, 14, 11, "Ablations and\nsize series\n(fixed, re-tuned)", fs=6.8)
box(ax, 56, 41, 14, 10, "Threshold\n(global and\nclass-cond.)", fs=6.8)
box(ax, 56, 25, 14, 10, "Shadow model\n(XGBoost and\nmatched)", fs=6.8)
box(ax, 56, 9, 14, 11, "LiRA\n(16 reference\nmodels)", fs=6.8)
box(ax, 75, 23, 14, 13, "Attack AUC,\nTPR at 1% and\n0.1% FPR;\nval. and non-\nmember AUC", fs=6.5)
box(ax, 93, 37, 12.5, 11, "Paired\ndifferences", fs=6.8)
box(ax, 93, 13, 12.5, 11, "Exploratory\ncorrelations", fs=6.8)
arrow(ax, 14.1, 29, 16.4, 29)
for y in (45, 30, 14.5): arrow(ax, 30.6, 29, 34.4, y)
for y1 in (45, 30, 14.5):
    for y2 in (46, 30, 14.5):
        ax.annotate("", xy=(55.4, y2), xytext=(49.6, y1), arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.5))
for y in (46, 30, 14.5): arrow(ax, 70.6, y, 74.4, 29.5)
arrow(ax, 89.6, 31, 92.4, 42); arrow(ax, 89.6, 28, 92.4, 18.5)
ax.text(53, 1.5, "Conceptual workflow. All analyses use the same five splits, so results are paired within a seed.", ha="center", fontsize=7, color=INK2)
fig.savefig(OUT + "fig2_workflow.png", bbox_inches="tight"); plt.close(fig)
