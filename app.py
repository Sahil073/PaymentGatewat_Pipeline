"""Dashboard.  streamlit run app.py   (reads everything from results/)"""
import json
from pathlib import Path
import pandas as pd, streamlit as st

R = Path("results")
st.set_page_config(page_title="Streaming, Drift-Aware Fraud Detection", layout="wide")
st.title("Streaming, Drift-Aware Fraud Detection System")

if not (R / "delay_summary.csv").exists():
    st.error("No results yet. Run:  python run_all.py --synthetic --quick   (or point --data-dir at IEEE-CIS)")
    st.stop()

info = json.loads((R / "data_summary.json").read_text(encoding="utf-8"))
if info.get("synthetic"):
    st.warning("These results come from SYNTHETIC data used to test the pipeline. They are not research results.")

page = st.sidebar.radio("Page", ["Overview", "Label delay", "Drift", "Explanations"])

if page == "Overview":
    c = st.columns(4)
    c[0].metric("Transactions", f"{info['rows']:,}"); c[1].metric("Fraud rate", f"{info['fraud_rate']:.2%}")
    c[2].metric("Days covered", f"{info['days']:.0f}"); c[3].metric("Test rows", f"{info['test_rows']:,}")
    st.subheader("Models at zero label delay (time-ordered test window)")
    st.dataframe(pd.read_csv(R / "model_metrics_delay0.csv").round(3), hide_index=True)
    st.subheader("Leakage check: random shuffle vs time-ordered split")
    leak = pd.read_csv(R / "leakage_check.csv"); st.dataframe(leak.round(3), hide_index=True)
    st.caption("The gap shows how the evaluation changes when transactions are shuffled.")

elif page == "Label delay":
    s = pd.read_csv(R / "delay_summary.csv")
    st.subheader("Degradation ratio = PR-AUC with delay / PR-AUC with instant labels")
    st.line_chart(s.pivot(index="delay", columns="model", values="ratio_mean"))
    st.subheader("PR-AUC by delay")
    st.line_chart(s.pivot(index="delay", columns="model", values="pr_auc_mean"))
    st.dataframe(s.round(3), hide_index=True)
    st.caption("Delay in days. The test window and retraining schedule are identical for every delay. "
               "Ratio CI = bootstrap over test rows (first seed). Delay is simulated: IEEE-CIS has no chargeback dates.")

elif page == "Drift":
    w = pd.read_csv(R / "drift_weekly_injected.csv"); d = json.loads((R / "drift_detection_summary.json").read_text(encoding="utf-8"))
    c = st.columns(3); c[0].metric("Injected shift (day)", f"{d['shift_day']:.0f}")
    c[1].metric("Detection lag (days)", "none" if pd.isna(d["detection_lag_days"]) else f"{d['detection_lag_days']:.0f}")
    c[2].metric("False-alarm rate (pre-shift)", f"{d['false_alarm_rate']:.0%}")
    st.subheader("Weekly PSI (label-free)")
    st.line_chart(w.set_index("week_start_day")[["psi_score", "psi_max_feature"]])
    st.caption("PSI > 0.25 is flagged as drift (rule of thumb).")
    cmp_ = pd.read_csv(R / "drift_retrain_comparison.csv")
    st.subheader("Weekly PR-AUC: drift-triggered retraining vs never retraining")
    st.line_chart(cmp_.pivot(index="week_start_day", columns="strategy", values="pr_auc"))
    ev = pd.read_csv(R / "drift_retrain_events.csv")
    st.write("Retraining events:"); st.dataframe(ev, hide_index=True)

else:
    ex = json.loads((R / "explanations.json").read_text(encoding="utf-8"))
    st.subheader("Highest-risk transactions scored by the initial graph XGBoost model")
    pick = st.selectbox("Transaction", ex, format_func=lambda e: f"ID {e['TransactionID']}  |  score {e['score']:.2f}  |  actual: {'FRAUD' if e['true_label'] else 'genuine'}")
    st.write("**Reason (feature attribution):**", pick["shap_reason"])
    if pick.get("attention_reason"):
        st.write("**Graph context (attention):**", pick["attention_reason"])
    st.caption("TreeSHAP explains the displayed XGBoost score. The optional graph context comes from the separate temporal GNN.")
