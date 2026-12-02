"""Plain-language reasons from TreeSHAP contributions (baseline / graph-feature XGBoost)
and from attention weights (temporal GNN)."""
import re, numpy as np

ENT_WORDS = {"card1": "card", "addr1": "billing address", "P_emaildomain": "email domain", "DeviceInfo": "device"}
WIN_WORDS = {"1h": "the last hour", "1d": "the last day", "7d": "the last 7 days"}

def _phrase(name, value, dec=None):
    if dec and name in dec:
        v = int(value) if value == value else -1
        label = dec[name][v] if 0 <= v < len(dec[name]) else "unknown"
        return f"{name[:-4]} is '{label}'"
    m = re.match(r"g_(.+)_cnt_(1h|1d|7d)$", name)
    if m:
        return f"this {ENT_WORDS.get(m.group(1), m.group(1))} appeared in {int(value)} earlier transactions in {WIN_WORDS[m.group(2)]}"
    m = re.match(r"g_(.+)_gap$", name)
    if m:
        secs = np.expm1(value)
        return f"this {ENT_WORDS.get(m.group(1), m.group(1))} was last seen {secs/3600:.1f} hours earlier"
    if name == "TransactionAmt":
        return f"the amount (${value:,.0f}) is unusual"
    if name == "log_amt":
        return f"the amount (about ${np.expm1(value):,.0f}) is unusual"
    return f"{name} = {value:.3g}"

def reason_text(names, values, contribs, score, top=3, dec=None):
    c = contribs[:-1]; order = np.argsort(-np.abs(c))[:top]
    ups = [(_phrase(names[i], values[i], dec), c[i]) for i in order if c[i] > 0]
    downs = [(_phrase(names[i], values[i], dec), c[i]) for i in order if c[i] < 0]
    s = f"Risk score {score:.2f}. "
    s += ("Raised mainly because " + "; ".join(p for p, _ in ups) + ". ") if ups else "No strong risk-raising signal. "
    if downs:
        s += "Lowered by: " + "; ".join(p for p, _ in downs) + "."
    return s

def attention_text(ent_names, att, nbr_rows, nbr_dt, top=1):
    """att/nbr_rows/nbr_dt: arrays (E,K). Describes the entity whose neighbours drew the most attention."""
    best = None
    for e, name in enumerate(ent_names):
        valid = nbr_rows[e] >= 0
        if not valid.any():
            continue
        w = att[e][valid].sum()
        if best is None or w > best[0]:
            best = (w, e, int(valid.sum()), float(np.expm1(nbr_dt[e][valid].min())))
    if best is None:
        return "No related earlier activity found."
    _, e, k, secs = best
    return (f"Most influential context: {k} earlier transactions on the same {ENT_WORDS.get(ent_names[e], ent_names[e])}, "
            f"the latest {secs/60:.0f} minutes before this one.")
