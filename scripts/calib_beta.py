"""Find BETA at which adding h (y += BETA*h) to the base has zero expected out-of-region gain (sim_step.py, cell hard).
For each BETA on a grid, REPS data sets (cell name 'calib', so they differ from the simulation's), R = 10 region-blocked
5-fold partitions, record-weighted mean gain of base+h over base. Usage: python calib_beta.py NREG REPS b1,b2,...
-> calib_<NREG>.csv (appends)."""
import os, sys, time, importlib, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import WORK, OUT_DIR
NREG, REPS, GRID = sys.argv[1], int(sys.argv[2]), [float(b) for b in sys.argv[3].split(",")]
OUT = os.path.join(OUT_DIR, f"calib_{NREG}.csv")
for b in GRID:
    sys.argv = ["sim_step.py", NREG, "calib", "0:0", str(b)]
    import sim_step; importlib.reload(sim_step)
    from tgfs2 import fold_sets, oof_rep, step_tests, default_model
    for rep in range(REPS):
        t0 = time.time(); X, y, g = sim_step.make(rep)
        base = [c for c in X.columns if c.startswith("country_")] + ["s1", "s2", "s3"]
        fs = fold_sets(len(y), g, 10, 5, seed=rep)
        Eb = oof_rep(X, y, base, fs, default_model); Eh = oof_rep(X, y, base + ["h"], fs, default_model)
        ug, ginv = np.unique(g, return_inverse=True); cnt = np.bincount(ginv).astype(float)
        r = step_tests(Eb, Eh[:, :, None], ginv, cnt, fs, which=("aug_nomax",), seed=rep)["aug_nomax"]
        pd.DataFrame([dict(nreg=int(NREG), beta=b, rep=rep, mean_gain=r["mean_gain"], T=r["T"],
                           sd_data=r["sd_data"], sd_part=r["sd_part"], seconds=time.time() - t0)]
                     ).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    print(NREG, b, "done", flush=True)
