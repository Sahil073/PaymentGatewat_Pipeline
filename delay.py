"""Delayed-label experiment. A training row is usable at time `now` only if t + delay <= now.
The test window and the retraining schedule are IDENTICAL for every delay, so only label freshness changes."""
import numpy as np, pandas as pd
from .config import *
from .metrics import pr_auc, bootstrap_ratio

def usable_rows(t, now, delay_days):
    return np.where(t + delay_days * DAY <= now)[0]

def rolling_predict(make_model, t, y, cutoff, end, delay_days, retrain_days, seed):
    scores = np.full(len(t), np.nan)
    for s in np.arange(cutoff, end, retrain_days * DAY):
        e = min(s + retrain_days * DAY, end)
        tr = usable_rows(t, s, delay_days)
        blk = np.where((t > s) & (t <= e))[0]
        if len(blk) == 0 or y[tr].sum() < 5:
            continue
        scores[blk] = make_model().fit(tr, seed).predict(blk)
    return scores

def delay_experiment(make_model, t, y, cutoff, end, name, delays=DELAYS, seeds=SEEDS, retrain_days=RETRAIN_DAYS):
    test = (t > cutoff) & (t <= end)
    runs, store = [], {}
    for d in delays:
        for s in seeds:
            sc = rolling_predict(make_model, t, y, cutoff, end, d, retrain_days, s)
            store[(d, s)] = sc
            ok = test & ~np.isnan(sc)
            runs.append(dict(model=name, delay=d, seed=s, pr_auc=pr_auc(y[ok], sc[ok]), n_test=int(ok.sum())))
    runs = pd.DataFrame(runs)
    base = runs[runs.delay == delays[0]].set_index("seed").pr_auc
    runs["ratio"] = runs.apply(lambda r: r.pr_auc / base[r.seed], axis=1)
    seed0 = seeds[0]; rows = []
    for d in delays:
        r = runs[runs.delay == d]
        ok = test & ~np.isnan(store[(d, seed0)]) & ~np.isnan(store[(delays[0], seed0)])
        lo, hi = bootstrap_ratio(y[ok], store[(d, seed0)][ok], store[(delays[0], seed0)][ok])
        rows.append(dict(model=name, delay=d, pr_auc_mean=r.pr_auc.mean(), pr_auc_std=r.pr_auc.std(ddof=0),
                         ratio_mean=r.ratio.mean(), ratio_std=r.ratio.std(ddof=0), ratio_ci_low=lo, ratio_ci_high=hi))
    return runs, pd.DataFrame(rows), store
