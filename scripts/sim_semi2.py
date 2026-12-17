"""Semi-synthetic CY-Bench study (Paper 2). Data exactly as in the v11 study (sim_tgfs.py; same seeds):
per replicate, CY-Bench maize, 300 random regions with all their region-years; base = country indicators;
candidates: 8 real variables, 3 calendar variables (sos, eos, season_days), 2 planted region labels, 3 planted noise
columns, and a planted signal (yield += 0.15 * sd(yield) * signal). 25% of regions are held out first.
Rules run here: aug (new TG-FS; one path gives 'aug' and ForwardStop 'aug_fs'), stabsel_xgb, boruta.
The v11 rules (tgfs_t = old, score_*, se_blocked, stabsel, ablations) were run on the same data sets.
Usage: python sim_semi2.py START:END [METHODS] -> semi2.csv (resumable per rep x method)
"""
import os, sys, time, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import WORK, OUT_DIR
import tgfs2, baselines2
from tgfs_v1 import holdout_r2

R0, R1 = (int(v) for v in sys.argv[1].split(":"))
METHODS = (sys.argv[2] if len(sys.argv) > 2 else "aug,stabsel_xgb,boruta").split(",")
OUT = os.environ.get("OUT", os.path.join(OUT_DIR, "semi2.csv")); BETA = 0.15; NREG = 300; NMAX = 10**9
cb = pd.read_csv(WORK + "/.cache/cybench/cybench_season_features.csv")
cb = cb[(cb.crop == "maize") & (cb["yield"] > 0)].reset_index(drop=True)
REAL = ["tavg_mean", "prec_total", "cwb_total", "rad_mean", "ssm_mean", "awc", "ndvi_max", "fpar_mean"]
CAL = ["sos", "eos", "season_days"]
REGS = cb.adm_id.unique()
done = set()
if os.path.exists(OUT): d0 = pd.read_csv(OUT); done = set(zip(d0.rep, d0.method))

for rep in range(R0, R1):
    if all((rep, m) in done for m in METHODS): continue
    rng = np.random.default_rng(424242 + rep)
    regs = rng.choice(REGS, NREG, replace=False); c = cb[cb.adm_id.isin(regs)]
    c = c.sample(min(NMAX, len(c)), random_state=rep).reset_index(drop=True); n = len(c)
    X = pd.get_dummies(c[["country"]], dtype=float).join(c[REAL + CAL])
    base = [col for col in X.columns if col.startswith("country_")]
    for i in (1, 2): X[f"label{i}"] = c.adm_id.map(pd.Series(rng.uniform(size=NREG), index=regs)).values
    for i in (1, 2, 3): X[f"noise{i}"] = rng.normal(size=n)
    X["signal"] = rng.normal(size=n)
    y = c["yield"].values + BETA * c["yield"].values.std() * X["signal"].values
    g = c.adm_id.values
    cands = {k: [k] for k in REAL + CAL + ["label1", "label2", "noise1", "noise2", "noise3", "signal"]}
    test_regs = rng.choice(regs, int(0.25 * NREG), replace=False)
    te = np.where(np.isin(g, test_regs))[0]; tr = np.where(~np.isin(g, test_regs))[0]
    Xtr, ytr, gtr = X.iloc[tr].reset_index(drop=True), y[tr], g[tr]
    def rec(m, S, log, sec):
        cols = base + [k for s in S for k in cands[s]]
        pd.DataFrame([dict(rep=rep, method=m, n_selected=len(S), selected="|".join(S), holdout_r2=holdout_r2(X, y, cols, tr, te),
                           signal_in=int("signal" in S), n_noise=sum(s.startswith("noise") for s in S),
                           n_label=sum(s.startswith("label") for s in S), n_cal=sum(s in CAL for s in S),
                           n_real=sum(s in REAL for s in S), seconds=sec, log=json.dumps(log))]
                     ).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    for m in METHODS:
        if (rep, m) in done: continue
        t0 = time.time()
        if m == "aug":
            r = tgfs2.select(Xtr, ytr, gtr, cands, base_cols=base, variant="aug", seed=rep, path=True, max_steps=10)
            sec = time.time() - t0
            if (rep, "aug_fs") not in done: rec("aug_fs", r["forwardstop"], dict(pvals=r["pvals"], path=r["path"]), sec)
            rec("aug", r["perstep"], r["log"], sec)
        elif m == "stabsel_xgb":
            S, log = baselines2.stabsel_xgb(Xtr, ytr, gtr, cands, base_cols=base, seed=rep); rec(m, S, log, time.time() - t0)
        elif m == "boruta":
            S, log = baselines2.boruta(Xtr, ytr, gtr, cands, base_cols=base, seed=rep); rec(m, S, log, time.time() - t0)
        print(f"semi rep {rep} {m}: {time.time()-t0:.0f} s", flush=True)
