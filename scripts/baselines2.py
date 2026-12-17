"""New comparison rules for Paper 2.

stabsel_xgb : stability selection (Meinshausen & Buhlmann 2010) with a nonlinear selector. On each of B random
              half-samples of the regions (region-blocked subsampling), XGBoost is fitted on base + all candidates,
              candidates are ranked by total split gain (summed over a candidate's columns), and the top q are
              recorded. Candidates selected in at least pi_thr of half-samples are returned. q as in the lasso
              version: floor(sqrt(pfer * (2 pi_thr - 1) * p)), p = number of candidates.
boruta      : Boruta (Kursa & Rudnicki 2010), written here after BorutaPy's defaults: random forest (100 trees,
              max_depth 7) on base + candidates + a shuffled shadow copy of every candidate column, impurity
              importance; a hit when a candidate's importance exceeds the largest shadow importance; after each
              iteration t, two-sided binomial tests of hits vs t/2, Benjamini-Hochberg at alpha then Bonferroni
              by t (BorutaPy's two-step correction); confirmed candidates are selected, tentative ones are not;
              at most 100 iterations. Records are treated as independent (Boruta has no notion of regions).
"""
import numpy as np, pandas as pd
from scipy import stats
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor

def stabsel_xgb(X, y, groups, candidates, base_cols=(), B=100, pi_thr=0.75, pfer=1.0, seed=0):
    rng = np.random.default_rng(seed)
    names = list(candidates); cols = list(base_cols) + [c for n in names for c in candidates[n]]
    p = len(names); q = max(1, int(np.floor(np.sqrt(pfer * (2 * pi_thr - 1) * p))))
    ug = np.unique(groups); freq = np.zeros(p); Xc = X[cols]
    for b in range(B):
        sub = np.isin(groups, rng.choice(ug, len(ug) // 2, replace=False))
        m = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, n_jobs=1, verbosity=0,
                         tree_method="hist", random_state=int(b)).fit(Xc[sub], y[sub])
        sc = m.get_booster().get_score(importance_type="total_gain")
        imp = np.array([sum(sc.get(c, 0.0) for c in candidates[nm]) for nm in names])
        top = np.argsort(-imp, kind="stable")[:q]; top = top[imp[top] > 0]
        freq[top] += 1
    freq /= B
    S = [names[i] for i in np.argsort(-freq) if freq[i] >= pi_thr]
    return S, [dict(q=q, p=p, freq={names[i]: round(float(freq[i]), 3) for i in range(p)})]

def boruta(X, y, groups, candidates, base_cols=(), max_iter=100, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    names = list(candidates); ccols = [c for n in names for c in candidates[n]]
    owner = np.array([i for i, n in enumerate(names) for _ in candidates[n]])
    Xb = X[list(base_cols)].to_numpy(float); Xc = X[ccols].to_numpy(float); yv = np.asarray(y, float)
    p = len(names); hits = np.zeros(p); status = np.zeros(p, int)        # 0 tentative, 1 confirmed, -1 rejected
    for t in range(1, max_iter + 1):
        live = status >= 0
        keepc = np.isin(owner, np.where(live)[0])
        Xs = np.column_stack([rng.permutation(col) for col in Xc[:, keepc].T])
        rf = RandomForestRegressor(n_estimators=100, max_depth=7, n_jobs=1, random_state=int(rng.integers(1 << 31)))
        rf.fit(np.column_stack([Xb, Xc[:, keepc], Xs]), yv)
        imp = rf.feature_importances_; nb = Xb.shape[1]; nk = keepc.sum()
        real = imp[nb:nb + nk]; shadow_max = imp[nb + nk:].max()
        own = owner[keepc]
        blk = np.full(p, -np.inf)
        for i, o in zip(real, own): blk[o] = max(blk[o], i)
        hits[live] += blk[live] > shadow_max
        und = np.where(status == 0)[0]
        if len(und) and t >= 5:
            p_hi = stats.binom.sf(hits[und] - 1, t, 0.5); p_lo = stats.binom.cdf(hits[und], t, 0.5)
            def bh(pv):
                o = np.argsort(pv); m = len(pv); adj = np.empty(m)
                adj[o] = np.minimum.accumulate((pv[o] * m / np.arange(1, m + 1))[::-1])[::-1]
                return adj
            acc = (bh(p_hi) < alpha) & (p_hi < alpha / t); rej = (bh(p_lo) < alpha) & (p_lo < alpha / t)
            status[und[acc]] = 1; status[und[rej]] = -1
        if (status != 0).all(): break
    S = [names[i] for i in range(p) if status[i] == 1]
    return S, [dict(iterations=t, hits={names[i]: int(hits[i]) for i in range(p)},
                    status={names[i]: int(status[i]) for i in range(p)})]
