"""Label-free drift monitoring (PSI) + drift-triggered retraining + injected-shift test."""
import numpy as np, pandas as pd
from config import *
from metrics import pr_auc

def psi(ref, cur, bins=10):
    ref = ref[~np.isnan(ref)]; cur = cur[~np.isnan(cur)]
    if len(ref) < 50 or len(cur) < 50:
        return np.nan
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-6, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))

def inject_shift(df, from_day, amt_factor=1.8, cols=("D1",), add=15.0):
    """Known synthetic shift: from `from_day` on, amounts scale up and selected features move."""
    d = df.copy(); m = d["day"] >= from_day
    d.loc[m, "TransactionAmt"] *= amt_factor
    d["log_amt"] = np.log1p(d["TransactionAmt"])
    for c in cols:
        if c in d:
            d.loc[m, c] = d.loc[m, c] + add
    return d

def weekly_psi(t, scores, X, feat_names, monitor_idx, ref_mask, start, end, step_days=7):
    rows = []
    for s in np.arange(start, end, step_days * DAY):
        m = (t > s) & (t <= s + step_days * DAY)
        if m.sum() < 50:
            continue
        p_score = psi(scores[ref_mask], scores[m])
        ps = [psi(X[ref_mask][:, j], X[m][:, j]) for j in monitor_idx]
        ps = np.nan_to_num(np.array(ps), nan=0.0)
        k = int(np.argmax(ps))
        rows.append(dict(week_start_day=s / DAY, psi_score=p_score, psi_max_feature=float(ps[k]),
                         top_feature=feat_names[monitor_idx[k]], drift=bool(max(0 if np.isnan(p_score) else p_score, ps[k]) > PSI_THRESHOLD)))
    return pd.DataFrame(rows)

def detection_summary(weekly, shift_day):
    pre = weekly[weekly.week_start_day + 7 <= shift_day]
    post = weekly[weekly.drift & (weekly.week_start_day + 7 > shift_day)]
    lag = float(post.week_start_day.iloc[0] + 7 - shift_day) if len(post) else np.nan
    return dict(shift_day=shift_day, detection_lag_days=lag,
                false_alarm_rate=float(pre.drift.mean()) if len(pre) else np.nan, n_pre_weeks=int(len(pre)))

def drift_triggered_run(make_model, t, y, X, monitor_idx, feat_names, cutoff, end, delay_days, seed=0, use_trigger=True):
    """Week by week: score with the current model, compute label-free PSI on that week, and if drift is flagged,
    retrain before the next week using only labels that have arrived by then."""
    model = make_model().fit(usable_idx(t, cutoff, delay_days), seed)
    ref = (t > cutoff - 14 * DAY) & (t <= cutoff)
    ref_scores = model.predict(np.where(ref)[0])
    out, events = [], []
    for s in np.arange(cutoff, end, 7 * DAY):
        blk = np.where((t > s) & (t <= s + 7 * DAY))[0]
        if len(blk) < 50:
            continue
        sc = model.predict(blk)
        p_score = psi(ref_scores, sc)
        ps = np.nan_to_num(np.array([psi(X[np.where(ref)[0]][:, j], X[blk][:, j]) for j in monitor_idx]), nan=0.0)
        flagged = max(0 if np.isnan(p_score) else p_score, ps.max()) > PSI_THRESHOLD
        out.append(dict(week_start_day=s / DAY, pr_auc=pr_auc(y[blk], sc) if y[blk].sum() else np.nan,
                        psi_score=p_score, psi_max_feature=float(ps.max()), flagged=bool(flagged)))
        if use_trigger and flagged:
            nxt = s + 7 * DAY
            tr = usable_idx(t, nxt, delay_days)
            if y[tr].sum() >= 5:
                model = make_model().fit(tr, seed)
                ref = (t > nxt - 14 * DAY) & (t <= nxt)       # new reference = most recent known window
                ref_scores = model.predict(np.where(ref)[0])
                events.append(dict(retrained_before_day=nxt / DAY, n_train=int(len(tr))))
    return pd.DataFrame(out), pd.DataFrame(events, columns=['retrained_before_day', 'n_train'])

def usable_idx(t, now, delay_days):
    return np.where(t + delay_days * DAY <= now)[0]
