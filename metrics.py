import numpy as np
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score
from config import ALERT_RATE

def pr_auc(y, s):
    return float(average_precision_score(y, s))

def evaluate(y, s, alert_rate=ALERT_RATE):
    """PR-AUC plus precision/recall/F1 at a fixed alert budget (top x% of scores)."""
    y = np.asarray(y); s = np.asarray(s)
    k = max(1, int(len(s) * alert_rate))
    pred = np.zeros(len(s), dtype=int)
    pred[np.argsort(-s, kind="stable")[:k]] = 1
    return dict(pr_auc=pr_auc(y, s), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                fraud_rate=float(y.mean()), n=int(len(y)))

def bootstrap_ratio(y, s_d, s_0, B=200, seed=0):
    """95% CI of PR-AUC(delay)/PR-AUC(0), resampling the same rows for both."""
    rng = np.random.default_rng(seed); y = np.asarray(y); n = len(y); out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].sum() == 0:
            continue
        base = pr_auc(y[i], s_0[i])
        if base > 0:
            out.append(pr_auc(y[i], s_d[i]) / base)
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if out else (np.nan, np.nan)
