"""Figure 4 of Paper 2: held-out R² and planted controls admitted on real data."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import apply_figure_style, panel_letter
from config import OUT_DIR
import numpy as np, pandas as pd, matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
apply_figure_style()
S = pd.read_csv(os.path.join(OUT_DIR, "select_real_summary.csv"))
RULES = ["TG-FS", "TG-FS + ForwardStop", "TG-FS v1", "Random CV, best score", "Blocked CV, best score", "Blocked CV, 1-SE rule",
         "Stability selection (lasso)", "Stability selection (XGBoost)", "Boruta"]
COL = {"TG-FS": "#1F4E9C", "TG-FS + ForwardStop": "#5B8BD0"}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3), sharey=True, gridspec_kw={"wspace": 0.08})
y = np.arange(len(RULES))[::-1]
for ax, (ds, title) in zip(axes, [("maize", "CY-Bench maize"), ("wheat", "CY-Bench wheat"), ("fao", "FAO")]):
    d = S[S.dataset == ds].set_index("rule")
    ax.axvline(d.r2_base.iloc[0], color="#9A9A9A", lw=0.8, ls="--", zorder=0)
    for yi, r in zip(y, RULES):
        m, sd = d.loc[r, "r2"], d.loc[r, "r2_sd"]; c = COL.get(r, "#6B6B6B")
        bad = d.loc[r, "ctrl_noise"] > 0 or d.loc[r, "ctrl_label"] > 0
        ax.errorbar(m, yi, xerr=sd, fmt="o", ms=5, color=c, mfc="white" if bad else c, mew=1.2, elinewidth=0.9, capsize=0)
        for col, key, xa in (("L", "ctrl_label", 0.80), ("N", "ctrl_noise", 0.995)):
            if d.loc[r, key] > 0:
                ax.text(xa, yi, f"{col} {d.loc[r, key] * 100:.0f}%", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, color="#B8452E")
    ax.set_title(title, x=0.07); ax.set_xlabel("Held-out R²")
    lo = min(d.r2_base.iloc[0], (d.r2 - d.r2_sd).min()); hi = (d.r2 + d.r2_sd).max()
    ax.set_xlim(lo - 0.02, hi + 0.21)
axes[0].set_yticks(y); axes[0].set_yticklabels(RULES)
axes[0].set_ylim(-0.6, len(RULES) - 0.4)
for ax, l in zip(axes, "abc"): panel_letter(ax, l, dx=0.0, dy=1.01)
# Methods:
# 1. Ten replicates per data set: 800 CY-Bench regions (maize, wheat) or all FAO country-crop records, with a planted noise column and a planted region label added as candidates.
# 2. Each rule selected variables on 75% of the regions (countries for FAO); XGBoost refitted on the selection was scored on the other 25%.
# 3. Points show the mean held-out R² over the ten replicates, bars one standard deviation; the dashed line is the model with the base variables only.
# 4. Open markers: the rule admitted a planted control in at least one replicate; L and N give the share of replicates admitting the fake label and the noise column.
f4 = os.path.join(OUT_DIR, "Figure_4_real.png"); fig.savefig(f4, dpi=400)
print("saved"); plt.close(fig)
