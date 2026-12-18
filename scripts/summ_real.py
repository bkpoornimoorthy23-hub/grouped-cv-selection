"""Real-data selection summary (Paper 2): new rules from real2_<ds>.csv (Kaggle job 5, merged), v11 rules on the same
replicates from results_v1/realrep_<ds>.csv. Writes select_real_summary.csv and select_real_vars.csv (selection frequencies)."""
import os, numpy as np, pandas as pd
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import OUT_DIR as H, V1_DIR
NAME = {"aug": "TG-FS", "aug_fs": "TG-FS + ForwardStop", "tgfs_t": "TG-FS v1", "score_random": "Random CV, best score",
        "score_blocked": "Blocked CV, best score", "se_blocked": "Blocked CV, 1-SE rule", "stabsel": "Stability selection (lasso)",
        "stabsel_xgb": "Stability selection (XGBoost)", "boruta": "Boruta"}
ORDER = list(dict.fromkeys(NAME.values()))
rows, freq = [], []
for ds in ["maize", "wheat", "fao"]:
    f = os.path.join(H, f"real2_{ds}.csv")
    new = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()
    old = pd.read_csv(os.path.join(V1_DIR, f"realrep_{ds}.csv"))
    d = pd.concat([new, old], ignore_index=True); d["rule"] = d.method.map(NAME); d = d[d.rule.notna()]
    for r, g in d.groupby("rule"):
        rows.append(dict(dataset=ds, rule=r, runs=len(g), n_selected=g.n_selected.mean(), ctrl_noise=g.ctrl_noise_in.mean(),
                         ctrl_label=g.ctrl_label_in.mean(), r2=g.holdout_r2.mean(), r2_sd=g.holdout_r2.std(),
                         r2_base=g.holdout_r2_base.mean() if "holdout_r2_base" in g and g.holdout_r2_base.notna().any() else np.nan,
                         minutes=g.seconds.mean() / 60))
        sel = g.selected.fillna("").str.split("|").explode(); sel = sel[sel != ""]
        for v, c in sel.value_counts().items(): freq.append(dict(dataset=ds, rule=r, variable=v, share=c / len(g)))
S = pd.DataFrame(rows); S["o"] = S.rule.map(ORDER.index); S = S.sort_values(["dataset", "o"]).drop(columns="o")
S.to_csv(os.path.join(H, "select_real_summary.csv"), index=False); pd.DataFrame(freq).to_csv(os.path.join(H, "select_real_vars.csv"), index=False)
pd.set_option("display.width", 200); print(S.round(3).to_string(index=False))

# paired held-out R² differences on the same replicates (blocked best-score minus TG-FS rule), with t intervals
from scipy import stats
pr = []
for ds in ("maize", "wheat", "fao"):
    new = pd.read_csv(os.path.join(H, f"real2_{ds}.csv")); old = pd.read_csv(os.path.join(V1_DIR, f"realrep_{ds}.csv"))
    b = old[old.method == "score_blocked"].set_index("rep").holdout_r2
    for m, lab in (("aug", "TG-FS"), ("aug_fs", "TG-FS + ForwardStop")):
        d = (b - new[new.method == m].set_index("rep").holdout_r2).dropna(); n = len(d)
        h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
        pr.append(dict(dataset=ds, rule=lab, n=n, gap=d.mean(), sd=d.std(ddof=1), lo=d.mean() - h, hi=d.mean() + h, tgfs_better=int((d < 0).sum())))
pd.DataFrame(pr).to_csv(os.path.join(H, "select_real_paired.csv"), index=False)
print(pd.DataFrame(pr).round(4).to_string(index=False))
