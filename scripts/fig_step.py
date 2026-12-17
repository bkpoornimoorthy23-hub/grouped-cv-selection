"""Figure 2 of Paper 2: false-admission rate of one forward step, per rule, in four cells (step_summary.csv)."""
import os
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import apply_figure_style, panel_letter
from config import OUT_DIR
HERE = os.path.dirname(os.path.abspath(__file__))
apply_figure_style()
s = pd.read_csv(os.path.join(OUT_DIR, "step_summary.csv"), keep_default_na=False, na_values=[""])
RULES = [("aug", "TG-FS (proposed)"), ("aug_eqw", "Equal region weights"), ("old", "TG-FS v1 (one partition)"),
         ("aug_nomax", "No maximum statistic"), ("aug_fold", "Folds as units")]
CELLS = [("null", 400, "All useless,\n400 regions"), ("null", 4000, "All useless,\n4,000 regions"),
         ("hard", 400, "Hard null,\n400 regions"), ("hard", 4000, "Hard null,\n4,000 regions")]
MARK = {"aug": ("o", "#1F4E9C"), "aug_eqw": ("s", "#7A8FB8"), "old": ("D", "#6B6B6B"),
        "aug_nomax": ("^", "#B07A2E"), "aug_fold": ("v", "#B8452E")}
fig, ax = plt.subplots(figsize=(7.2, 3.0))
w = 0.15
for i, (rule, lab) in enumerate(RULES):
    m, c = MARK[rule]
    for j, (cell, nreg, _) in enumerate(CELLS):
        r = s[(s.cell == cell) & (s.n_regions == nreg) & (s.rule == rule)]
        if r.empty: continue
        r = r.iloc[0]; x = j + (i - 2) * w
        ax.errorbar(x, 100 * r.rate, yerr=[[100 * (r.rate - r.lo95)], [100 * (r.hi95 - r.rate)]], fmt=m, color=c,
                    ms=5, capsize=2, lw=1, label=lab if j == 0 else None, mfc=c if rule == "aug" else "white")
ax.axhline(5, color="#6B6B6B", lw=0.8, ls="--"); ax.text(-0.52, 5.6, "nominal 5%", ha="left", va="bottom", color="#6B6B6B", fontsize=7)
ax.set_xticks(range(4)); ax.set_xticklabels([c[2] for c in CELLS])
ax.set_ylabel("Steps admitting a\nuseless candidate (%)"); ax.set_ylim(0, 45); ax.set_xlim(-0.55, 3.55)
ax.legend(loc="upper left", ncol=3, fontsize=7, handletextpad=0.3, columnspacing=1.0)
fig.tight_layout()
# Methods:
# 1. Simulated grouped data (10 countries; 400 or 4,000 regions); every true signal already in the model.
# 2. 'All useless': 9 candidates with no value for unseen regions; 'Hard null': one candidate with zero expected gain plus 4 useless ones.
# 3. One forward step, 10 region-blocked 5-fold CV partitions; all rules computed from the same model fits.
# 4. Points: share of 200 replicates in which the rule's step p-value was below 0.05; bars: Wilson 95% intervals.
out = os.path.join(OUT_DIR, "Figure_2_step_calibration.png")
fig.savefig(out, dpi=400)
print("saved")
plt.close(fig)
