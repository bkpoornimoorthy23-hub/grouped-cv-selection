"""TG-FS rebuilt on the repeat-augmented region-level test of Paper 1 (Paper 2 method code).

At each forward step, every remaining candidate c is added in turn to the current set S and the model is refitted
under R repeats of region-blocked K-fold CV (the same fold sets for S and for S+c). For repeat r and region g,
G[r,g,c] is the mean reduction in out-of-fold squared error of the region's records. With region weights w_g
(records per region, so the target is record-level MSE; or equal weights in an ablation):
    m_c      = sum_g w_g * mean_r G[r,g,c]                      mean gain
    Vdata    = weighted covariance over regions of mean_r G[r,g,.], times sum(w^2)   (region sampling)
    Vpart    = covariance over repeats of sum_g w_g G[r,g,.], divided by R          (fold-assignment noise)
    V = Vdata + Vpart,  T_c = m_c / sqrt(V_cc),  df_c by Welch-Satterthwaite (G_eff = 1/sum w^2, R)
The best candidate j = argmax T_c is tested with a one-sided max-t test: p = P(max_c Z_c >= T_j), Z multivariate t
with correlation V / sqrt(diag V diag V') and df_j, by Monte Carlo (Hothorn, Bretz & Westfall 2008, single step).
Variants computed from the same fits (so one set of model fits gives every rule's step p-value):
    aug      repeat-augmented max-t, record weights (proposed)
    aug_nomax  same statistic, chosen candidate tested against its own t distribution (no max over candidates)
    aug_eqw    repeat-augmented max-t with equal region weights
    aug_fold   max-t with the K*R fold gains as units (ordinary t over pooled folds; no region units)
    old        Paper-2 v11 rule: max-statistic sign-flip over regions of the gains of the first partition only
Stopping rules: per-step (add while p < alpha) and ForwardStop (G'Sell et al. 2016) on the step p-values of the path.
"""
import numpy as np, pandas as pd
from scipy import stats, sparse
from xgboost import XGBRegressor
from sklearn.model_selection import GroupKFold

def default_model(n_jobs=1):
    return XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, n_jobs=n_jobs, verbosity=0, tree_method="hist")

def fold_sets(n, groups, R, k=5, seed=0):
    """R region-blocked K-fold partitions; partition r uses seed + 1000*r (partition 0 matches the v11 code)."""
    return [list(GroupKFold(n_splits=k, shuffle=True, random_state=seed + 1000 * r).split(np.arange(n), groups=groups))
            for r in range(R)]

def oof_sqerr(X, y, cols, folds, make_model):
    e = np.empty(len(y))
    for tr, te in folds:
        if len(cols) == 0:
            p = np.full(len(te), y[tr].mean())
        else:
            p = make_model().fit(X.iloc[tr][cols], y[tr]).predict(X.iloc[te][cols])
        e[te] = (y[te] - p) ** 2
    return e

def oof_rep(X, y, cols, fsets, make_model):
    return np.stack([oof_sqerr(X, y, cols, fs, make_model) for fs in fsets])      # (R, n)

def _maxt_p(T, V, j, df, nsim, rng):
    """One-sided single-step max-t p-value for candidate j."""
    v = np.diag(V).copy(); ok = v > 0
    if not ok[j]: return 1.0
    Vs = V[np.ix_(ok, ok)]; sd = np.sqrt(np.diag(Vs)); C = Vs / np.outer(sd, sd)
    w, Q = np.linalg.eigh((C + C.T) / 2); L = Q * np.sqrt(np.clip(w, 0, None))
    Z = rng.standard_normal((nsim, C.shape[0])) @ L.T
    if np.isfinite(df): Z = Z / np.sqrt(rng.chisquare(df, size=(nsim, 1)) / df)
    return float((1 + (Z.max(1) >= T[j]).sum()) / (nsim + 1))

def _cov_parts(Gr, w):
    """Gr: (R, G, C) region gains per repeat; w: (G,) weights summing to 1. Returns m, Vdata, Vpart, Geff."""
    R = Gr.shape[0]; sw2 = (w ** 2).sum()
    Gm = Gr.mean(0)                                        # (G, C)
    m = w @ Gm
    Dc = Gm - m
    Vdata = (Dc.T * w) @ Dc / (1 - sw2) * sw2
    Dbar = np.einsum("g,rgc->rc", w, Gr)                    # (R, C)
    Vpart = np.cov(Dbar, rowvar=False, ddof=1).reshape(Gr.shape[2], Gr.shape[2]) / R if R > 1 else np.zeros_like(Vdata)
    return m, Vdata, Vpart, 1.0 / sw2

def _welch_df(vd, vp, Geff, R):
    v = vd + vp
    den = vd ** 2 / (Geff - 1) + (vp ** 2 / (R - 1) if R > 1 else 0.0)
    return np.where(den > 0, v ** 2 / np.where(den > 0, den, 1), np.inf)

def step_tests(Eb, Ec, ginv, cnt, fsets, which=("aug",), nsim=20000, n_flip=999, seed=0):
    """Eb: (R, n) errors of current set; Ec: (R, n, C) errors with each candidate added.
    Returns {variant: dict(j=chosen index, T=stat, p=p-value)}."""
    rng = np.random.default_rng(seed)
    R, n, C = Ec.shape; Gn = len(cnt)
    D = Eb[:, :, None] - Ec                                              # (R, n, C)
    A = sparse.csr_matrix((1.0 / cnt[ginv], (ginv, np.arange(n))), shape=(Gn, n))   # region means
    Gr = np.stack([A @ D[r] for r in range(R)])                          # (R, G, C)
    out = {}
    wrec = cnt / cnt.sum()
    for var in which:
        if var in ("aug", "aug_nomax", "aug_eqw"):
            w = wrec if var != "aug_eqw" else np.full(Gn, 1.0 / Gn)
            m, Vd, Vp, Geff = _cov_parts(Gr, w); V = Vd + Vp; v = np.diag(V)
            T = np.where(v > 0, m / np.sqrt(np.where(v > 0, v, 1)), 0.0)
            df = _welch_df(np.diag(Vd), np.diag(Vp), Geff, R)
            j = int(np.argmax(T))
            if var == "aug_nomax":
                p = float(stats.t.sf(T[j], df[j])) if v[j] > 0 else 1.0
            else:
                p = _maxt_p(T, V, j, df[j], nsim, rng)
            out[var] = dict(j=j, T=float(T[j]), p=p, mean_gain=float(m[j]), sd_data=float(np.sqrt(Vd[j, j])),
                            sd_part=float(np.sqrt(max(Vp[j, j], 0))), df=float(df[j]))
        elif var == "aug_fold":
            Fg = np.array([[D[r][te].mean(0) for _, te in fsets[r]] for r in range(R)]).reshape(-1, C)   # (K*R, C)
            k = Fg.shape[0]; m = Fg.mean(0); V = np.cov(Fg, rowvar=False, ddof=1).reshape(C, C) / k; v = np.diag(V)
            T = np.where(v > 0, m / np.sqrt(np.where(v > 0, v, 1)), 0.0); j = int(np.argmax(T))
            out[var] = dict(j=j, T=float(T[j]), p=_maxt_p(T, V, j, k - 1, nsim, rng))
        elif var == "old":
            G2 = Gr[0]                                                      # v11 used one partition
            w = wrec; sw2 = (w ** 2).sum()
            def Tw(M):
                mm = w @ M; vv = (w[:, None] * (M - mm) ** 2).sum(0) / (1 - sw2)
                return np.where(vv > 0, mm / np.sqrt(np.clip(vv, 1e-300, None) * sw2), 0.0)
            T = Tw(G2); j = int(np.argmax(T))
            F = rng.choice([-1.0, 1.0], size=(n_flip, Gn))
            Tp = np.array([Tw(f[:, None] * G2).max() for f in F])
            out[var] = dict(j=j, T=float(T[j]), p=float((1 + (Tp >= T[j]).sum()) / (n_flip + 1)))
    return out

def forward_stop(pvals, q=0.10):
    """ForwardStop (G'Sell et al. 2016): largest k with mean_{i<=k} -log(1-p_i) <= q (0 if none)."""
    s = np.cumsum(-np.log(np.clip(1 - np.asarray(pvals, float), 1e-300, None)))
    ok = np.where(s / np.arange(1, len(s) + 1) <= q)[0]
    return int(ok[-1] + 1) if len(ok) else 0

def select(X, y, groups, candidates, base_cols=(), variant="aug", alpha=0.05, R=10, k=5, seed=0,
           make_model=default_model, max_steps=None, path=False, q_fs=0.10, nsim=20000):
    """Forward selection gated by `variant`'s step test.
    path=False: stop at the first step with p >= alpha (per-step rule).
    path=True : continue past it (up to max_steps, or until ForwardStop can no longer admit more steps), and
                return both the per-step and the ForwardStop selections, which share the path.
    Returns dict(perstep=[...], forwardstop=[...] or None, log=[...])."""
    Rv = 1 if variant == "old" else R
    fs = fold_sets(len(y), groups, Rv, k, seed)
    ug, ginv = np.unique(groups, return_inverse=True); cnt = np.bincount(ginv).astype(float)
    cols = lambda names: list(base_cols) + [c for nm in names for c in candidates[nm]]
    S, log, pv = [], [], []
    Eb = oof_rep(X, y, cols(S), fs, make_model)
    remaining = list(candidates); kmax = max_steps or len(remaining)
    stopped = False
    while remaining and len(S) < kmax:
        Ec = np.stack([oof_rep(X, y, cols(S + [c]), fs, make_model) for c in remaining], axis=2)
        r = step_tests(Eb, Ec, ginv, cnt, fs, which=(variant,), nsim=nsim, seed=seed * 7919 + len(S))[variant]
        j = r["j"]; acc = r["p"] < alpha
        log.append(dict(step=len(S) + 1, best=remaining[j], accepted_perstep=bool(acc and not stopped),
                        **{kk: vv for kk, vv in r.items() if kk != "j"}))
        if not acc: stopped = True
        if stopped and not path: break
        pv.append(r["p"])
        S.append(remaining.pop(j)); Eb = Ec[:, :, j]
        if path:   # ForwardStop cannot select beyond k unless S_k <= q*k; stop once impossible within kmax
            s = np.cumsum(-np.log(np.clip(1 - np.array(pv), 1e-300, None)))
            if s[-1] > q_fs * kmax: break
    nps = next((i for i, p in enumerate(pv) if p >= alpha), len(pv))
    res = dict(perstep=S[:nps], log=log, path=list(S), pvals=pv)
    res["forwardstop"] = S[:forward_stop(pv, q_fs)] if path else None
    return res
