"""Run one Paper 2 job on a Kaggle CPU notebook (4 cores): python run_job.py JOB   (JOB = 1..5; 9 = one-minute test)

1. Checks that this environment draws the same simulated data and folds as the author's machine (aborts if not) and
   reports whether XGBoost fits match exactly.
2. Prepares a work folder with the data, then runs the job's tasks, four at a time, each in its own process.
3. Writes every result to /kaggle/working/out/ and packs them into /kaggle/working/job<JOB>_results.zip.
Tasks are resumable: running the same job again skips the replicates already in out/.
"""
import os, sys, glob, json, shutil, subprocess, time, zlib, platform
import numpy as np, pandas as pd

JOB = int(sys.argv[1])
HERE = os.path.dirname(os.path.abspath(__file__))
# in the repository the analysis scripts sit in ../scripts; in the Kaggle upload they sat next to this file
CODE = os.path.join(os.path.dirname(HERE), "scripts") if os.path.isdir(os.path.join(os.path.dirname(HERE), "scripts")) else HERE
PKG = os.path.dirname(CODE)
INPUT = "/kaggle/input" if os.path.isdir("/kaggle/input") else PKG
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("work_local")
OUTD = os.path.join(WORK, "out"); os.makedirs(OUTD, exist_ok=True)

JOBS = {
    1: [("sim_synth2.py", ["signal", f"{a}:{a+10}"], f"synth2_signal_{a}.csv") for a in (0, 10, 20, 30)],
    2: [("sim_synth2.py", ["null", f"{a}:{a+10}"], f"synth2_null_{a}.csv") for a in (0, 10, 20, 30)],
    3: [("sim_semi2.py", [f"{a}:{a+10}"], f"semi2_{a}.csv") for a in (0, 10, 20, 30)],
    4: [("sim_synth2.py", ["signal2000", f"{a}:{a+5}"], f"synth2_signal2000_{a}.csv") for a in (0, 5, 10, 15)],
    5: [("real_rep2.py", [ds, f"{a}:{a+5}"], f"real2_{ds}_{a}.csv") for ds in ("maize", "wheat") for a in (0, 5)]
       + [("real_rep2.py", ["fao", "0:10"], "real2_fao_0.csv")],
    9: [("sim_synth2.py", ["null", "0:1", "stabsel_xgb"], "test_job9.csv")],   # 1-minute test
}

def fingerprint():
    """Data, fold and model fingerprints (expected values computed on the author's machine)."""
    from sklearn.model_selection import GroupKFold
    from xgboost import XGBRegressor
    rng = np.random.default_rng(zlib.crc32(b"synth|signal|0"))
    a = rng.normal(0, 1, 10); b = rng.normal(0, 0.7, 250); c = rng.uniform(size=250); d = rng.choice(250, 62, replace=False)
    data = float(a.sum() + b.sum() + c.sum() + d.sum())
    g = np.repeat(np.arange(250), 16)
    te = list(GroupKFold(n_splits=5, shuffle=True, random_state=0).split(np.arange(len(g)), groups=g))[0][1]
    folds = int(te.sum())
    r2 = np.random.default_rng(1); X = r2.normal(size=(2000, 5)); y = X[:, 0] + np.sin(X[:, 1]) + r2.normal(size=2000)
    m = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, n_jobs=1, verbosity=0, tree_method="hist").fit(X, y)
    model = float(m.predict(X[:50]).astype(float).sum())
    return data, folds, model

FP = os.path.join(HERE, "fingerprint.json")
EXPECTED = json.load(open(FP)) if os.path.exists(FP) else None

if __name__ == "__main__":
    import sklearn, xgboost, scipy
    vers = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, xgboost=xgboost.__version__, cpus=os.cpu_count())
    print("versions:", vers, flush=True)
    fp = fingerprint(); print("fingerprint:", fp, flush=True)
    if EXPECTED is not None:
        ok_data = abs(fp[0] - EXPECTED["data"]) < 1e-9 and fp[1] == EXPECTED["folds"]
        ok_model = abs(fp[2] - EXPECTED["model"]) < 1e-6
        print("data and folds identical to the author's machine:", ok_data, "| XGBoost fits identical:", ok_model, flush=True)
        if not ok_data:
            sys.exit("STOP: this environment draws different data or folds. Please send the 'versions' line above to Claude.")
    json.dump(dict(job=JOB, versions=vers, fingerprint=fp), open(os.path.join(OUTD, f"env_job{JOB}.json"), "w"), indent=1)
    if JOB == 0: sys.exit(0)

    # work folder with the data where the scripts expect it
    os.environ["CS_WORKDIR"] = WORK
    cyd = os.path.join(WORK, ".cache", "cybench"); exd = os.path.join(WORK, ".cache", "ext")
    os.makedirs(cyd, exist_ok=True); os.makedirs(exd, exist_ok=True)
    import gzip, hashlib
    dst = os.path.join(cyd, "cybench_season_features.csv")
    if not os.path.exists(dst):
        parts = {}
        for f in glob.glob(os.path.join(INPUT, "**", "cyb_part*"), recursive=True):
            k = int(os.path.basename(f).split("part")[1].split(".")[0]); parts.setdefault(k, f)
        with open(dst, "wb") as out:
            for k in sorted(parts):
                f = parts[k]; out.write(gzip.open(f).read() if f.endswith(".gz") else open(f, "rb").read())
        md5 = hashlib.md5(open(dst, "rb").read()).hexdigest(); print("CY-Bench parts:", len(parts), "md5", md5, flush=True)
        if EXPECTED and md5 != EXPECTED.get("cyb_md5"): sys.exit("STOP: the CY-Bench file was not rebuilt exactly; are all cyb_part files in the dataset?")
    fao = glob.glob(os.path.join(INPUT, "**", "fao_model.csv*"), recursive=True)[0]
    FD = pd.read_csv(fao, dtype={"Area": str, "Item": str}); FD.to_pickle(os.path.join(exd, "fao_model.pkl"))
    codew = os.path.join(WORK, "code"); shutil.copytree(CODE, codew, dirs_exist_ok=True)

    tasks = JOBS[JOB]; running = []; t0 = time.time()
    env0 = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    def launch(t):
        script, args, out = t
        env = dict(env0, OUT=os.path.join(OUTD, out))
        log = open(os.path.join(OUTD, out.replace(".csv", ".log")), "a")
        return subprocess.Popen([sys.executable, os.path.join(codew, script)] + args, cwd=codew, env=env, stdout=log, stderr=subprocess.STDOUT)
    queue = list(tasks)
    while queue or running:
        while queue and len(running) < 4:
            t = queue.pop(0); running.append((t, launch(t))); print("started", t[0], *t[1], flush=True)
        time.sleep(30)
        for t, p in list(running):
            if p.poll() is not None:
                running.remove((t, p)); print(f"finished {t[0]} {' '.join(t[1])} (exit {p.returncode}) at {(time.time()-t0)/60:.0f} min", flush=True)
    zp = shutil.make_archive(os.path.join(WORK, f"job{JOB}_results"), "zip", OUTD)
    print("ALL DONE:", zp, f"{(time.time()-t0)/60:.0f} min", flush=True)
