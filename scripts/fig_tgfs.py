"""Figure 1 (TG-FS flow diagram) and Figure 3 (signals found vs false selections) of Paper 2."""
import os
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import apply_figure_style, panel_letter
from config import OUT_DIR
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
HERE = os.path.dirname(os.path.abspath(__file__))
apply_figure_style()

# ---------------- Figure 1: flow diagram
fig, ax = plt.subplots(figsize=(7.2, 3.1)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
def box(x, y, w, h, txt, fc="#EEF2F8", ec="#1F4E9C", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8, weight="bold" if bold else "normal", wrap=True)
def arr(x0, y0, x1, y1, txt=None, tx=0, ty=0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1, color="#333333"))
    if txt: ax.text((x0 + x1) / 2 + tx, (y0 + y1) / 2 + ty, txt, fontsize=7, ha="center", va="center", color="#333333")
box(1, 29, 19, 10, "Current set S\n(base variables\nat start)", bold=True)
box(26, 29, 19, 10, "Refit with each\ncandidate on the\nsame 10 blocked\nCV partitions")
box(51, 29, 19, 10, "Loss reduction\nper held-out region\nand partition")
box(76, 29, 23, 10, "Max-t test of the\nbest candidate\n(regions + partitions)")
arr(20.8, 34, 25.2, 34); arr(45.8, 34, 50.2, 34); arr(70.8, 34, 75.2, 34)
cx, cy = 87.5, 18
ax.add_patch(Polygon([[cx, cy + 6.5], [cx + 10, cy], [cx, cy - 6.5], [cx - 10, cy]], closed=True, fc="white", ec="#1F4E9C", lw=1))
ax.text(cx, cy, "p < 0.05 ?", ha="center", va="center", fontsize=8)
arr(87.5, 28.6, 87.5, 24.9)
box(51, 13, 21, 10, "Admit the best\ncandidate ĉ:\nS ← S ∪ {ĉ}", fc="#E8F3EA", ec="#2E7D32")
arr(77.3, 18, 72.6, 18, "yes", 0, 1.6)
arr(51, 22, 12, 28.4)
ax.text(30, 23.4, "next step", fontsize=7, color="#333333", ha="center")
box(76, 0.5, 23, 6, "Stop (per-step rule)", fc="#FBEDEA", ec="#B8452E")
arr(87.5, 11.4, 87.5, 7.3, "no", 2.5, 0)
box(1, 1, 44, 14, "ForwardStop variant: continue the path past\nthe first p ≥ 0.05 and keep the first k̂ steps,\nk̂ = max{k : mean of −log(1−pᵢ), i ≤ k, ≤ q}", fc="#F5F5F5", ec="#6B6B6B")
# Methods:
# 1. Schematic of the TG-FS algorithm as implemented in tgfs2.py; no data.
f1 = os.path.join(OUT_DIR, "Figure_1_tgfs.png"); fig.savefig(f1, dpi=400)
print("saved"); plt.close(fig)

# ---------------- Figure 3: signals found vs false selections
S = pd.read_csv(os.path.join(OUT_DIR, "select_synth_summary.csv"), keep_default_na=False, na_values=[""])
STY = {"TG-FS": ("o", "#1F4E9C", True), "TG-FS + ForwardStop": ("s", "#1F4E9C", True), "TG-FS v1": ("D", "#6B6B6B", False),
       "Random CV, best score": ("v", "#B8452E", False), "Blocked CV, best score": ("^", "#B8452E", True),
       "Blocked CV, 1-SE rule": ("^", "#B07A2E", False), "Stability selection (lasso)": ("P", "#5E8C61", False),
       "Stability selection (XGBoost)": ("X", "#5E8C61", True), "Boruta": ("*", "#7B4F9E", True)}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
for ax, cell, ttl in [(axs[0], "signal", "250 regions"), (axs[1], "signal2000", "2,000 regions")]:
    d = S[S.cell == cell]
    for _, r in d.iterrows():
        m, c, fill = STY[r.rule]
        ax.plot(100 * r.any_false, 100 * (r.strong_found + r.weak_found) / 2, m, color=c, ms=7 if m == "*" else 5.5,
                mfc=c if fill else "white", mew=1.1, label=r.rule if cell == "signal" else None, ls="none")
    ax.set_title(ttl, loc="left"); ax.set_xlim(-6, 106); ax.set_ylim(-4, 104)
    ax.set_xlabel("Replicates with ≥1 false selection (%)")
axs[0].set_ylabel("Signals found (%)")
axs[0].annotate("better", xy=(4, 99), xytext=(14, 64), fontsize=7, color="#6B6B6B", arrowprops=dict(arrowstyle="->", color="#6B6B6B", lw=0.8))
panel_letter(axs[0], "a"); panel_letter(axs[1], "b")
fig.legend(loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02), handletextpad=0.3, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.17, 1, 1))
# Methods:
# 1. Synthetic grouped data: 10 countries, 250 regions (40 replicates) or 2,000 regions (20 replicates); 3 strong and 3 weak signals among 14 candidates.
# 2. A quarter of the regions held out before selection; each rule selected from the remaining regions.
# 3. x: share of replicates in which the rule selected at least one region-structured noise variable or region label.
# 4. y: mean share of the six signals selected (strong and weak weighted equally).
f3 = os.path.join(OUT_DIR, "Figure_3_selection.png"); fig.savefig(f3, dpi=400)
print("saved"); plt.close(fig)
