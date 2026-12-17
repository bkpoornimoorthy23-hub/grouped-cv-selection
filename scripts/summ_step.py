"""Summarise step calibration (sim_step.py): false-admission rate at alpha = 0.05 per rule, with Wilson 95% intervals.
Writes step_summary.csv."""
import os, glob, numpy as np, pandas as pd
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import OUT_DIR
HERE = OUT_DIR

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z ** 2 / n; c = (p + z ** 2 / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h

NAMES = {"aug": "TG-FS new (repeat-augmented max-t)", "old": "TG-FS v11 (sign-flip max, 1 partition)",
         "aug_nomax": "Ablation: no max over candidates", "aug_eqw": "Ablation: equal region weights",
         "aug_fold": "Ablation: folds as units", "h_own": "Zero-gain candidate's own t test"}
rows = []
for f in sorted(glob.glob(os.path.join(OUT_DIR, "step_*_*.csv"))):
    d = pd.read_csv(f)
    if d.empty: continue
    cell = os.path.basename(f).split("_")[1]; nreg = int(d.nreg.iloc[0])   # 'null' would read as NaN
    cols = {v: f"{v}_p" for v in ("aug", "old", "aug_nomax", "aug_eqw", "aug_fold")}
    if "h_p" in d: cols["h_own"] = "h_p"
    for v, c in cols.items():
        k = int((d[c] < 0.05).sum()); n = int(d[c].notna().sum()); lo, hi = wilson(k, n)
        rows.append(dict(cell=cell, n_regions=nreg, rule=v, label=NAMES[v], runs=n, admissions=k,
                         rate=k / n if n else np.nan, lo95=lo, hi95=hi,
                         mean_records=d.n.mean(), beta=d.beta.iloc[0],
                         h_mean_gain=d.h_mean_gain.mean() if "h_mean_gain" in d else np.nan,
                         h_mean_gain_se=d.h_mean_gain.std() / np.sqrt(len(d)) if "h_mean_gain" in d else np.nan))
out = pd.DataFrame(rows); out.to_csv(os.path.join(OUT_DIR, "step_summary.csv"), index=False)
print(out[["cell", "n_regions", "rule", "runs", "admissions", "rate", "lo95", "hi95", "h_mean_gain"]].round(4).to_string(index=False))
