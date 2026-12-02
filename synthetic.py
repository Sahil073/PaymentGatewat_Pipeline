"""IEEE-CIS-shaped synthetic data (fraud rings + a regime change at day ~115).
Only for testing the pipeline. Numbers on this data are NOT research results."""
import numpy as np, pandas as pd
from .config import DAY

def make_synthetic(n=60000, days=180, seed=0, fraud_rate=0.035):
    rng = np.random.default_rng(seed)
    n_f = int(n * fraud_rate); n_l = n - n_f
    emails = np.array(["gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "icloud.com", "anonymous.com"])
    dev_pool = np.array([f"dev_{i}" for i in range(1500)])
    # legitimate traffic
    t_l = rng.uniform(0, days * DAY, n_l)
    legit = dict(
        t=t_l, card1=rng.integers(1000, 4000, n_l), addr1=rng.integers(100, 400, n_l).astype(float),
        email=rng.choice(emails, n_l, p=[.4, .2, .15, .12, .1, .03]),
        dev=np.where(rng.random(n_l) < 0.35, rng.choice(dev_pool, n_l), None),
        amt=np.exp(rng.normal(3.8, 1.0, n_l)), prod=rng.choice(list("WCRHS"), n_l, p=[.6, .1, .1, .1, .1]),
        fraud=np.zeros(n_l, int))
    # fraud rings: short bursts sharing cards/devices/addresses
    n_rings = 12
    starts = np.sort(rng.uniform(0, days - 12, n_rings)) * DAY
    n_ring = int(0.65 * n_f)
    r = rng.integers(0, n_rings, n_ring)
    t_r = starts[r] + rng.uniform(0, 10 * DAY, n_ring)
    new_r = (t_r / DAY) >= 115
    ring = dict(
        t=t_r, card1=5000 + r * 10 + rng.integers(0, 6, n_ring), addr1=(500 + r).astype(float),
        email=np.where(rng.random(n_ring) < 0.7, "anonymous.com", rng.choice(emails, n_ring)),
        dev=np.where(rng.random(n_ring) < 0.8, np.array([f"ringdev_{a}_{b}" for a, b in zip(r, rng.integers(0, 3, n_ring))]), None),
        amt=np.exp(rng.normal(4.4, 0.8, n_ring)) * np.where(new_r, 1.8, 1.0),
        prod=np.where(new_r, "C", "W"), fraud=np.ones(n_ring, int))
    # lone fraud (no shared entities)
    n_lone = n_f - n_ring
    t_n = rng.uniform(0, days * DAY, n_lone); new_n = (t_n / DAY) >= 115
    lone = dict(
        t=t_n, card1=rng.integers(1000, 4000, n_lone), addr1=rng.integers(100, 400, n_lone).astype(float),
        email=np.where(new_n, "icloud.com", "hotmail.com"),
        dev=np.where(rng.random(n_lone) < 0.2, rng.choice(dev_pool, n_lone), None),
        amt=np.exp(rng.normal(4.8, 1.0, n_lone)) * np.where(new_n, 1.8, 1.0),
        prod=np.where(new_n, "C", "W"), fraud=np.ones(n_lone, int))
    parts = [legit, ring, lone]
    cat = lambda k: np.concatenate([p[k] for p in parts])
    f = cat("fraud")
    df = pd.DataFrame({
        "TransactionID": 2987000 + np.arange(n), "isFraud": f, "TransactionDT": cat("t"),
        "TransactionAmt": cat("amt"), "ProductCD": cat("prod"), "card1": cat("card1"),
        "card4": rng.choice(["visa", "mastercard"], n), "card6": rng.choice(["debit", "credit"], n),
        "addr1": cat("addr1"), "P_emaildomain": cat("email"), "DeviceInfo": cat("dev"),
        "C1": rng.poisson(1 + 2 * f), "C2": rng.poisson(1 + 2 * f), "D1": rng.normal(30 - 10 * f, 20),
        "V1": rng.normal(0.4 * f, 1), "V2": rng.normal(0.4 * f, 1), "V3": rng.normal(0, 1)})
    for c in ["D1", "V1", "V2", "V3"]:
        df.loc[rng.random(n) < 0.15, c] = np.nan
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)
