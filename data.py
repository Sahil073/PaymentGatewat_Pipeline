import numpy as np, pandas as pd
from pathlib import Path
from config import *

def load_ieee(data_dir):
    d = Path(data_dir)
    tr = pd.read_csv(d / "train_transaction.csv")
    idp = d / "train_identity.csv"
    if idp.exists():
        tr = tr.merge(pd.read_csv(idp), on="TransactionID", how="left")
    return tr

def prepare(df):
    """Sort strictly by time. Everything downstream relies on row order = time order."""
    df = df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    for entity in ENTITIES:
        if entity not in df:
            df[entity] = np.nan
    df["day"] = df["TransactionDT"] / DAY
    df["hour"] = (df["TransactionDT"] % DAY) / 3600.0
    df["log_amt"] = np.log1p(df["TransactionAmt"])
    return df

def split_times(df, frac=CUTOFF_FRAC):
    t0, t1 = df.TransactionDT.min(), df.TransactionDT.max()
    return float(t0 + (t1 - t0) * frac), float(t1)

def encode_categoricals(df, fit_mask):
    """Category codes learned on the training window only (unseen -> NaN)."""
    enc = []; df.attrs["cats"] = {}
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype) in ("str", "string"):
            if c in NOT_FEATURES or c in ID_COLS:
                continue
            cats = pd.Index(df.loc[fit_mask, c].dropna().unique())
            codes = pd.Categorical(df[c], categories=cats).codes.astype("float32")
            codes[codes < 0] = np.nan
            df[c + "_enc"] = codes; df.attrs["cats"][c + "_enc"] = list(cats)
            enc.append(c + "_enc")
    return df, enc

def select_features(df, enc_cols, fit_mask, max_numeric=120):
    num = [c for c in df.columns
           if pd.api.types.is_numeric_dtype(df[c]) and c not in ID_COLS and c not in NOT_FEATURES
           and not c.endswith("_enc")]
    num = sorted(num, key=lambda c: -df.loc[fit_mask, c].notna().mean())[:max_numeric]
    return num + enc_cols
