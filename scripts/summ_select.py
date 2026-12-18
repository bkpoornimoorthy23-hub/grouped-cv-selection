"""Summaries of the selection studies (Paper 2). New rules from synth2_*.csv / semi2.csv; v11 rules (same data sets,
same seeds) from results_v1/synth_*.csv and results_v1/*.csv. Writes select_synth_summary.csv and select_semi_summary.csv."""
import os, numpy as np, pandas as pd
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import OUT_DIR as H, V1_DIR
NAME = {"aug": "TG-FS", "aug_fs": "TG-FS + ForwardStop", "old": "TG-FS v1", "tgfs_t": "TG-FS v1",
        "score_random": "Random CV, best score", "score_blocked": "Blocked CV, best score", "se_blocked": "Blocked CV, 1-SE rule",
        "stabsel": "Stability selection (lasso)", "stabsel_xgb": "Stability selection (XGBoost)", "boruta": "Boruta"}
ORDER = list(dict.fromkeys(NAME.values()))
def wil(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
rows = []
for cell in ["signal", "null", "signal2000"]:
    new = pd.read_csv(os.path.join(H, f"synth2_{cell}.csv"))
    old = pd.read_csv(os.path.join(V1_DIR, f"synth_{cell}.csv")) if cell != "signal2000" else pd.DataFrame()
    if len(old): old = old[old.method.isin(["tgfs_t", "score_random", "score_blocked", "se_blocked", "stabsel"])]
    d = pd.concat([new, old], ignore_index=True); d["rule"] = d.method.map(NAME); d = d[d.rule.notna()]
    # in the global-null cell the s- and w-columns have no effect, so every selected variable is false
    d["n_false"] = d.n_selected if cell == "null" else d.n_null + d.n_label
    d["fdp"] = np.where(d.n_selected > 0, d.n_false / d.n_selected.clip(lower=1), 0)
    for r, g in d.groupby("rule"):
        n = len(g); k = int((g.n_false > 0).sum()); lo, hi = wil(k, n)
        sf = np.nan if cell == "null" else g.n_strong.mean() / 3; wf = np.nan if cell == "null" else g.n_weak.mean() / 3
        rows.append(dict(cell=cell, rule=r, runs=n, strong_found=sf, weak_found=wf,
                         any_false=k / n, any_false_lo=lo, any_false_hi=hi, mean_false=g.n_false.mean(),
                         mean_label=g.n_label.mean(), fdp=g.fdp.mean(), n_selected=g.n_selected.mean(),
                         r2=g.holdout_r2.mean(), r2_sd=g.holdout_r2.std(), oracle_r2=g.oracle_r2.mean(),
                         minutes=g.seconds.mean() / 60))
S = pd.DataFrame(rows); S["o"] = S.rule.map(ORDER.index); S = S.sort_values(["cell", "o"]).drop(columns="o")
S.to_csv(os.path.join(H, "select_synth_summary.csv"), index=False)
pd.set_option("display.width", 220)
print(S[["cell", "rule", "runs", "strong_found", "weak_found", "any_false", "mean_false", "fdp", "r2", "oracle_r2", "minutes"]].round(3).to_string(index=False))

# semi-synthetic
new = pd.read_csv(os.path.join(H, "semi2.csv"))
old = pd.concat([pd.read_csv(os.path.join(V1_DIR, f)) for f in ("tgfs_sim_a.csv", "tgfs_sim_b.csv")] +
                [pd.read_csv(os.path.join(V1_DIR, "tgfs_sim_abl.csv"))], ignore_index=True)
old = old[old.method.isin(["tgfs_t", "score_random", "score_blocked", "se_blocked", "stabsel"])]
d = pd.concat([new, old], ignore_index=True); d["rule"] = d.method.map(NAME); d = d[d.rule.notna()]
rows = []
for r, g in d.groupby("rule"):
    n = len(g); k = int(((g.n_noise + g.n_label) > 0).sum()); lo, hi = wil(k, n)
    rows.append(dict(rule=r, runs=n, signal_found=g.signal_in.mean(), any_planted_null=k / n, lo=lo, hi=hi,
                     noise=g.n_noise.mean(), labels=g.n_label.mean(), calendar=g.n_cal.mean(), real=g.n_real.mean(),
                     n_selected=g.n_selected.mean(), r2=g.holdout_r2.mean(), r2_sd=g.holdout_r2.std(), minutes=g.seconds.mean() / 60))
T = pd.DataFrame(rows); T["o"] = T.rule.map(ORDER.index); T = T.sort_values("o").drop(columns="o")
T.to_csv(os.path.join(H, "select_semi_summary.csv"), index=False)
print(T.round(3).to_string(index=False))
