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

def attention_text(ent_names, att, nbr_rows, nbr_dt):
    """Report the highest-weight neighbor within each available entity type."""
    context = []
    for e, name in enumerate(ent_names):
        valid = np.flatnonzero(nbr_rows[e] >= 0)
        if valid.size:
            neighbor = valid[np.argmax(att[e, valid])]
            minutes = np.expm1(nbr_dt[e, neighbor]) / 60
            entity = ENT_WORDS.get(name, name)
            context.append(f"{entity}: highest-attention match was {minutes:.1f} minutes earlier")
    return ". ".join(context) + "." if context else "No related earlier activity found."
