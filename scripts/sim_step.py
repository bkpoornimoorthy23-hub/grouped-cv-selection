"""Step calibration: how often does one forward step admit a candidate when every true signal is already in the model?

Per replicate: 10 countries, NREG regions (equal shares), NPR records per region (NPR = 7.5 on average: each region
gets 5-10 records).
  y = country effect + region effect (sd 0.7) + 0.5*s1 + 0.5*s2 + 0.5*(s3^2-1)/sqrt(2) + e
  Base (already in the model): country indicators, s1, s2, s3.
  Candidates (all useless given the base, 9): n1-n4 region-structured noise, L1, L2 random region labels,
  p1 a proxy of s1 (0.9 s1 + noise), p3 a proxy of s3, z1 record-level noise.
Cell "hard": the candidates are h, n1, L1, p1, z1, where y also contains BETA*h and BETA is set (calib_beta.py) so
that adding h to the base has zero expected gain on unseen regions: the boundary of the null of no gain.
Records per region: 5-10 with 400 regions, 3-5 with 4,000 regions (to bound computing time).
One forward step: R = 10 region-blocked 5-fold partitions; the same model fits give the step p-value of every rule
(aug, aug_nomax, aug_eqw, aug_fold, old). A rule makes a false admission when its p < 0.05.
Usage: python sim_step.py NREG CELL START:END [BETA] -> step_<CELL>_<NREG>.csv (resumable by rep)
"""
import os, sys, time, zlib, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import WORK, OUT_DIR
from tgfs2 import fold_sets, oof_rep, step_tests, default_model

NREG = int(sys.argv[1]); CELL = sys.argv[2]; R0, R1 = (int(v) for v in sys.argv[3].split(":"))
BETA = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
OUT = os.environ.get("OUT", os.path.join(OUT_DIR, f"step_{CELL}_{NREG}.csv")); NC = 10; R = 10
VARIANTS = ("aug", "aug_nomax", "aug_eqw", "aug_fold", "old")

def make(rep):
    rng = np.random.default_rng(zlib.crc32(f"step|{CELL}|{NREG}|{rep}".encode()))
    npr = rng.integers(5, 11, NREG) if NREG <= 1000 else rng.integers(3, 6, NREG)
    reg = np.repeat(np.arange(NREG), npr); n = len(reg)
    ctry = (np.arange(NREG) * NC // NREG)[reg]
    y = rng.normal(0, 1, NC)[ctry] + rng.normal(0, 0.7, NREG)[reg] + rng.normal(0, 1, n)
    X = pd.get_dummies(pd.Series(ctry, name="c").astype(str), prefix="country", dtype=float)
    sp = lambda: np.sqrt(0.5) * rng.normal(size=NREG)[reg] + np.sqrt(0.5) * rng.normal(size=n)
    for v in ["s1", "s2", "s3", "n1", "n2", "n3", "n4"]: X[v] = sp()
    for v in ["L1", "L2"]: X[v] = rng.uniform(size=NREG)[reg]
    X["p1"] = 0.9 * X.s1 + np.sqrt(1 - 0.81) * sp()
    X["p3"] = 0.9 * X.s3 + np.sqrt(1 - 0.81) * sp()
    X["z1"] = rng.normal(size=n)
    X["h"] = sp()
    y = y + 0.5 * X.s1 + 0.5 * X.s2 + 0.5 * (X.s3 ** 2 - 1) / np.sqrt(2) + BETA * X.h
    return X, np.asarray(y, float), reg

if __name__ == "__main__":
    done = set(pd.read_csv(OUT).rep) if os.path.exists(OUT) else set()
    CANDS = ["n1", "n2", "n3", "n4", "L1", "L2", "p1", "p3", "z1"] if CELL == "null" else ["h", "n1", "L1", "p1", "z1"]
    for rep in range(R0, R1):
        if rep in done: continue
        t0 = time.time(); X, y, g = make(rep)
        base = [c for c in X.columns if c.startswith("country_")] + ["s1", "s2", "s3"]
        fs = fold_sets(len(y), g, R, 5, seed=rep)
        Eb = oof_rep(X, y, base, fs, default_model)
        Ec = np.stack([oof_rep(X, y, base + [c], fs, default_model) for c in CANDS], axis=2)
        ug, ginv = np.unique(g, return_inverse=True); cnt = np.bincount(ginv).astype(float)
        res = step_tests(Eb, Ec, ginv, cnt, fs, which=VARIANTS, seed=rep)
        row = dict(rep=rep, cell=CELL, nreg=NREG, beta=BETA, n=len(y), seconds=time.time() - t0)
        if CELL == "hard":   # the zero-gain candidate's own statistic, whatever the rule picked
            G = step_tests(Eb, Ec[:, :, [0]], ginv, cnt, fs, which=("aug_nomax",), seed=rep)["aug_nomax"]
            row.update(h_mean_gain=G["mean_gain"], h_T=G["T"], h_p=G["p"])
        for v, r in res.items():
            row[f"{v}_best"] = CANDS[r["j"]]; row[f"{v}_T"] = r["T"]; row[f"{v}_p"] = r["p"]
            for kk in ("mean_gain", "sd_data", "sd_part", "df"):
                if kk in r: row[f"{v}_{kk}"] = r[kk]
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        print(f"NREG {NREG} rep {rep}: {time.time()-t0:.0f} s", flush=True)
