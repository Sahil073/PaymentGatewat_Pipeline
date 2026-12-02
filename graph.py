"""Causal 'temporal graph' built from proxy entities (card, address, email domain, device).
Nodes = entities, edges = transactions. Every feature uses ONLY earlier events and NEVER labels,
so it is safe under any label delay."""
import numpy as np, pandas as pd
from .config import *

BIG = 2 ** 32

def _codes(series):
    c, _ = pd.factorize(series)          # NaN -> -1
    return c.astype(np.int64)

def _sorted(codes, t):
    n = len(t)
    order = np.lexsort((np.arange(n), t, codes))
    return order, codes[order], t[order].astype(np.int64)

def entity_features(codes, t, windows=WINDOWS):
    """For each transaction: how many earlier transactions touched the same entity within each window."""
    n = len(t); order, sc, st = _sorted(codes, t)
    key = sc * BIG + st; pos = np.arange(n)
    group_start = np.searchsorted(sc, sc, side="left")
    out = {}
    for name, w in windows.items():
        lo = np.searchsorted(key, sc * BIG + (st - w), side="left")
        v = np.empty(n); v[order] = pos - np.maximum(lo, group_start)
        v[codes < 0] = 0
        out[name] = v
    same = np.zeros(n, bool); same[1:] = sc[1:] == sc[:-1]
    prev = np.empty(n); prev[0] = 0; prev[1:] = st[1:] - st[:-1]
    gap = np.where(same, prev, 30 * DAY).astype(float)
    g = np.empty(n); g[order] = gap; g[codes < 0] = 30 * DAY
    out["gap"] = np.log1p(g)
    return out

def build_graph_features(df, ents=ENTITIES):
    t = df["TransactionDT"].to_numpy(); cols = {}
    for e in ents:
        f = entity_features(_codes(df[e]), t)
        for k, v in f.items():
            cols[f"g_{e}_{'gap' if k == 'gap' else 'cnt_' + k}"] = v.astype("float32")
    return pd.DataFrame(cols, index=df.index)

def neighbour_index(codes, t, K=K_NEIGHBOURS, max_age=NEIGHBOUR_MAX_AGE):
    """Row ids of the K most recent EARLIER transactions on the same entity (-1 = none) + log time gaps."""
    n = len(t); order, sc, st = _sorted(codes, t); pos = np.arange(n)
    nb = np.full((n, K), -1, np.int64); dt = np.zeros((n, K), np.float32)
    for k in range(1, K + 1):
        p = pos - k; pc = np.maximum(p, 0)
        ok = (p >= 0) & (sc[pc] == sc) & (sc >= 0) & ((st - st[pc]) <= max_age)
        nb[ok, k - 1] = order[p[ok]]
        dt[ok, k - 1] = np.log1p((st - st[pc])[ok])
    NB = np.full((n, K), -1, np.int64); DT = np.zeros((n, K), np.float32)
    NB[order] = nb; DT[order] = dt
    return NB, DT

def build_neighbours(df, ents=ENTITIES):
    t = df["TransactionDT"].to_numpy(); NBs, DTs = [], []
    for e in ents:
        nb, dt = neighbour_index(_codes(df[e]), t); NBs.append(nb); DTs.append(dt)
    return np.stack(NBs, 1), np.stack(DTs, 1)   # (N,E,K)
