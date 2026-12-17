"""Synthetic grouped data with known truth (Paper 2): which variables does each selection rule admit?

Data as in the v11 study (sim_synth.py; same seeds, so cells 'signal' and 'null' reproduce its data sets exactly):
  NC = 10 countries x RPC regions each, NPR records per region.
  y = country effect + region effect + 0.5*s1 + 0.5*s2 + 0.5*(s3^2 - 1)/sqrt(2) + 0.25*(w1 + w2 + w3) + e
  Every continuous candidate = sqrt(0.5)*region part + sqrt(0.5)*record part. Candidates (14): strong s1-s3,
  weak w1-w3, region-structured nulls n1-n6, region labels L1, L2. Base: country indicators.
Cells: signal and null (RPC 25, NPR 16: 250 regions, 4,000 records), signal2000 (RPC 200, NPR 4: 2,000 regions,
8,000 records). 25% of regions are held out first; selection uses the rest.
Rules run here: aug (new TG-FS; one path gives the per-step rule 'aug' and ForwardStop 'aug_fs'), stabsel_xgb,
boruta; and in signal2000 also old (v11 TG-FS), score_random, score_blocked, se_blocked, stabsel (lasso).
Usage: python sim_synth2.py CELL START:END [METHODS] -> synth2_<cell>.csv (resumable per rep x method)
"""
import os, sys, time, json, zlib, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import WORK, OUT_DIR
import tgfs2, baselines2
from tgfs_v1 import run_method as run_old, holdout_r2

CELL = sys.argv[1]; R0, R1 = (int(v) for v in sys.argv[2].split(":"))
DEFAULT = "aug,stabsel_xgb,boruta" if CELL in ("signal", "null") else \
          "aug,old,stabsel_xgb,boruta,stabsel,se_blocked,score_blocked,score_random"
METHODS = (sys.argv[3] if len(sys.argv) > 3 else DEFAULT).split(",")
OUT = os.environ.get("OUT", os.path.join(OUT_DIR, f"synth2_{CELL}.csv"))
NC = 10; RPC, NPR = (200, 4) if CELL.endswith("2000") else (25, 16)
STRONG, WEAK = ["s1", "s2", "s3"], ["w1", "w2", "w3"]; NULLS = [f"n{i}" for i in range(1, 7)]; LABELS = ["L1", "L2"]

def make(rep):
    rng = np.random.default_rng(zlib.crc32(f"synth|{CELL}|{rep}".encode()))
    R = NC * RPC; reg = np.repeat(np.arange(R), NPR); ctry = reg // RPC; n = len(reg)
    y = rng.normal(0, 1, NC)[ctry] + rng.normal(0, 0.7, R)[reg] + rng.normal(0, 1, n)
    X = pd.get_dummies(pd.Series(ctry, name="c").astype(str), prefix="country", dtype=float)
    for v in STRONG + WEAK + NULLS:
        X[v] = np.sqrt(0.5) * rng.normal(size=R)[reg] + np.sqrt(0.5) * rng.normal(size=n)
    for v in LABELS: X[v] = rng.uniform(size=R)[reg]
    if CELL.startswith("signal"):
        y = y + 0.5 * X.s1 + 0.5 * X.s2 + 0.5 * (X.s3 ** 2 - 1) / np.sqrt(2) + 0.25 * (X.w1 + X.w2 + X.w3)
    test = rng.choice(R, R // 4, replace=False)
    te = np.where(np.isin(reg, test))[0]; tr = np.where(~np.isin(reg, test))[0]
    return X, np.asarray(y, float), reg, tr, te

def write(row):
    pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)

if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT): d0 = pd.read_csv(OUT); done = set(zip(d0.rep, d0.method))
    cands = {k: [k] for k in STRONG + WEAK + NULLS + LABELS}
    for rep in range(R0, R1):
        X, y, g, tr, te = make(rep); base = [c for c in X.columns if c.startswith("country_")]
        Xtr = X.iloc[tr].reset_index(drop=True); ytr, gtr = y[tr], g[tr]
        oracle = holdout_r2(X, y, base + STRONG + WEAK, tr, te) if CELL.startswith("signal") else holdout_r2(X, y, base, tr, te)
        def rec(m, S, log, sec):
            cols = base + [k for s in S for k in cands[s]]
            write(dict(rep=rep, cell=CELL, method=m, n_selected=len(S), selected="|".join(S),
                       n_strong=sum(s in STRONG for s in S), n_weak=sum(s in WEAK for s in S),
                       n_null=sum(s in NULLS for s in S), n_label=sum(s in LABELS for s in S),
                       holdout_r2=holdout_r2(X, y, cols, tr, te), oracle_r2=oracle, seconds=sec, log=json.dumps(log)))
        for m in METHODS:
            if (rep, m) in done: continue
            t0 = time.time()
            if m == "aug":
                r = tgfs2.select(Xtr, ytr, gtr, cands, base_cols=base, variant="aug", seed=rep, path=True, max_steps=10)
                sec = time.time() - t0
                if (rep, "aug_fs") not in done: rec("aug_fs", r["forwardstop"], dict(pvals=r["pvals"], path=r["path"]), sec)
                rec("aug", r["perstep"], r["log"], sec)
            elif m == "old":
                r = tgfs2.select(Xtr, ytr, gtr, cands, base_cols=base, variant="old", seed=rep)
                rec(m, r["perstep"], r["log"], time.time() - t0)
            elif m == "stabsel_xgb":
                S, log = baselines2.stabsel_xgb(Xtr, ytr, gtr, cands, base_cols=base, seed=rep); rec(m, S, log, time.time() - t0)
            elif m == "boruta":
                S, log = baselines2.boruta(Xtr, ytr, gtr, cands, base_cols=base, seed=rep); rec(m, S, log, time.time() - t0)
            else:
                S, log = run_old(m, Xtr, ytr, gtr, cands, base_cols=base, seed=rep); rec(m, S, log, time.time() - t0)
            print(f"{CELL} rep {rep} {m}: {time.time()-t0:.0f} s", flush=True)
