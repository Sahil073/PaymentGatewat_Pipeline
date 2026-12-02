"""Run fraud detection experiments and write the Streamlit dashboard inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import DAY, ENTITIES, SEEDS
from data import encode_categoricals, load_ieee, prepare, select_features, split_times
from delay import delay_experiment
from drift import detection_summary, drift_triggered_run, inject_shift
from explain import attention_text, reason_text
from graph import build_graph_features, build_neighbours
from metrics import evaluate
from models import XGBModel
from synthetic import make_synthetic


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def baseline_matrix(frame, fit_mask):
    encoded, categories = encode_categoricals(frame.copy(), fit_mask)
    features = select_features(encoded, categories, fit_mask)
    return encoded[features].to_numpy(dtype="float32"), features, encoded.attrs["cats"]


def matrix(frame, graph_features, fit_mask):
    base, features, categories = baseline_matrix(frame, fit_mask)
    all_features = features + list(graph_features.columns)
    combined = np.column_stack([base, graph_features.to_numpy()])
    return base, features, combined, all_features, categories


def leakage_check(frame, y, train, trees):
    ids = np.arange(len(y))
    random_train, random_test = train_test_split(
        ids, train_size=int(train.sum()), random_state=0, stratify=y
    )
    rows = []
    for split, tr, te in (
        ("time_ordered", ids[train], ids[~train]),
        ("random_shuffle", random_train, random_test),
    ):
        X, names, _ = baseline_matrix(frame, np.isin(ids, tr))
        model = XGBModel(X, y, names, n_estimators=trees).fit(tr)
        rows.append(dict(split=split, **evaluate(y[te], model.predict(te))))
    return pd.DataFrame(rows)


def run(args):
    out = args.output_dir
    frame = prepare(make_synthetic(n=6000 if args.quick else 60000, seed=args.seed)
                    if args.synthetic else load_ieee(args.data_dir))
    t = frame.TransactionDT.to_numpy()
    y = frame.isFraud.to_numpy()
    cutoff, end = split_times(frame)
    train = t <= cutoff
    test_ids = np.flatnonzero(~train)
    if len(np.unique(y[train])) < 2 or len(np.unique(y[~train])) < 2:
        raise ValueError("Both chronological splits must contain fraud and genuine transactions.")

    trees = 20 if args.quick else 300
    seeds = (args.seed,) if args.quick else tuple(args.seed + s for s in SEEDS)
    graph = build_graph_features(frame)
    base, names, combined, all_names, categories = matrix(frame, graph, train)

    def make_baseline():
        return XGBModel(base, y, names, n_estimators=trees)

    def make_graph():
        return XGBModel(combined, y, all_names, n_estimators=trees)

    factories = {"tabular_xgb": make_baseline, "graph_xgb": make_graph}
    if not args.skip_gnn:
        import torch
        from gnn import GNNModel

        if args.quick:
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        neighbors, gaps = build_neighbours(frame)

        def make_gnn():
            return GNNModel(base, y, neighbors, gaps, train, epochs=1 if args.quick else 5)

        factories["temporal_gnn"] = make_gnn

    runs, summaries, metrics = [], [], []
    for name, factory in factories.items():
        print(f"Running delayed-label replay for {name}", flush=True)
        details, summary, scores = delay_experiment(factory, t, y, cutoff, end, name, seeds=seeds)
        zero = scores[(0, seeds[0])]
        valid = ~np.isnan(zero) & ~train
        metrics.append(dict(model=name, seed=seeds[0], **evaluate(y[valid], zero[valid])))
        runs.append(details)
        summaries.append(summary)

    print("Running leakage check, drift experiments, and explanations", flush=True)
    shift_day = (cutoff + (end - cutoff) / 2) / DAY
    shifted = inject_shift(frame, shift_day)
    _, _, shifted_X, _, _ = matrix(shifted, graph, train)
    monitored = [all_names.index(name) for name in ("TransactionAmt", "log_amt", "D1")
                 if name in all_names]

    def make_shifted():
        return XGBModel(shifted_X, y, all_names, n_estimators=trees)

    drift_args = (make_shifted, t, y, shifted_X, monitored, all_names, cutoff, end)
    fixed, _ = drift_triggered_run(*drift_args, delay_days=7, seed=args.seed, use_trigger=False)
    adaptive, events = drift_triggered_run(*drift_args, delay_days=7, seed=args.seed)
    weekly_drift = fixed.rename(columns={"flagged": "drift"})
    drift = detection_summary(weekly_drift, shift_day)
    drift = {key: None if pd.isna(value) else value for key, value in drift.items()}
    comparison = pd.concat([fixed.assign(strategy="fixed"), adaptive.assign(strategy="drift_triggered")])

    initial = np.flatnonzero(train)
    graph_model = make_graph().fit(initial, args.seed)
    scores = graph_model.predict(test_ids)
    highest = np.argsort(-scores, kind="stable")[:20]
    top = test_ids[highest]
    contributions = graph_model.contribs(top)
    attention = None
    if not args.skip_gnn:
        _, attention = make_gnn().fit(initial, args.seed).predict(top, return_att=True)
    explanations = []
    for i, row in enumerate(top):
        score = float(scores[highest[i]])
        explanations.append(dict(
            TransactionID=int(frame.TransactionID.iloc[row]), score=score, true_label=int(y[row]),
            shap_reason=reason_text(all_names, combined[row], contributions[i], score, dec=categories),
            attention_reason=None if attention is None else attention_text(
                ENTITIES, attention[i], neighbors[row], gaps[row]
            ),
        ))

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "data_summary.json", dict(
        synthetic=args.synthetic, rows=len(frame), fraud_rate=float(y.mean()),
        days=float((end - t.min()) / DAY), test_rows=len(test_ids),
    ))
    pd.DataFrame(metrics).to_csv(out / "model_metrics_delay0.csv", index=False)
    leakage_check(frame, y, train, trees).to_csv(out / "leakage_check.csv", index=False)
    pd.concat(runs).to_csv(out / "delay_runs.csv", index=False)
    pd.concat(summaries).to_csv(out / "delay_summary.csv", index=False)
    weekly_drift.to_csv(out / "drift_weekly_injected.csv", index=False)
    write_json(out / "drift_detection_summary.json", drift)
    comparison.to_csv(out / "drift_retrain_comparison.csv", index=False)
    events.to_csv(out / "drift_retrain_events.csv", index=False)
    write_json(out / "explanations.json", explanations)
    print(f"Results written to {out.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true", help="Generate demo transactions.")
    source.add_argument("--data-dir", type=Path, help="Directory containing the IEEE-CIS CSVs.")
    parser.add_argument("--quick", action="store_true", help="Use fewer rows, training iterations, and seeds.")
    parser.add_argument("--skip-gnn", action="store_true", help="Run only the XGBoost models.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
