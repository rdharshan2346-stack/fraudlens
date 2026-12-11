"""Streamlit dashboard for the PaySim fraud model.

Lets a user fill in a transaction (or load one of two presets — a known
fraud pattern and a normal payment) and see the fraud probability as a
gauge, plus the top 3 SHAP-driven reasons behind that score. Uses the same
src.scoring.FraudScorer as api/main.py so the dashboard and the API never
disagree.
"""
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.scoring import RISK_HIGH_THRESHOLD, RISK_MEDIUM_THRESHOLD, TRANSACTION_TYPES, FraudScorer

SAMPLE_FRAUD = dict(
    step=1, type="TRANSFER", amount=181.0,
    nameOrig="C1231006815", oldbalanceOrg=181.0, newbalanceOrig=0.0,
    nameDest="C1666544295", oldbalanceDest=0.0, newbalanceDest=0.0,
)
SAMPLE_NORMAL = dict(
    step=10, type="PAYMENT", amount=9839.64,
    nameOrig="C1231006816", oldbalanceOrg=170136.0, newbalanceOrig=160296.36,
    nameDest="M1979787155", oldbalanceDest=0.0, newbalanceDest=0.0,
)

GAUGE_BANDS = [
    (0.0, RISK_MEDIUM_THRESHOLD, "#2ecc71"),
    (RISK_MEDIUM_THRESHOLD, RISK_HIGH_THRESHOLD, "#f1c40f"),
    (RISK_HIGH_THRESHOLD, 1.0, "#e74c3c"),
]


@st.cache_resource
def get_scorer():
    return FraudScorer()


def render_gauge(probability: float, risk_label: str):
    fig, ax = plt.subplots(figsize=(4, 2.6), subplot_kw={"aspect": "equal"})
    for low, high, color in GAUGE_BANDS:
        ax.add_patch(mpatches.Wedge((0, 0), 1, 180 - high * 180, 180 - low * 180, width=0.3, color=color))

    angle = np.radians(180 - probability * 180)
    ax.plot([0, 0.8 * np.cos(angle)], [0, 0.8 * np.sin(angle)], color="black", linewidth=2)
    ax.scatter([0], [0], color="black", s=40, zorder=5)

    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.axis("off")
    ax.set_title(f"{probability:.1%} fraud probability — {risk_label.upper()}")
    return fig


st.set_page_config(page_title="PaySim Fraud Detection", layout="centered")
st.title("PaySim Fraud Detection Dashboard")

scorer = get_scorer()
st.caption(f"Model: {scorer.model_name}")

if "form_values" not in st.session_state:
    st.session_state.form_values = SAMPLE_NORMAL.copy()

sample_col1, sample_col2 = st.columns(2)
if sample_col1.button("Load sample fraud transaction"):
    st.session_state.form_values = SAMPLE_FRAUD.copy()
    st.rerun()
if sample_col2.button("Load sample normal transaction"):
    st.session_state.form_values = SAMPLE_NORMAL.copy()
    st.rerun()

values = st.session_state.form_values

with st.form("transaction_form"):
    step = st.number_input("Step (simulation hour)", min_value=1, max_value=744, value=int(values["step"]))
    txn_type = st.selectbox("Transaction type", TRANSACTION_TYPES, index=TRANSACTION_TYPES.index(values["type"]))
    amount = st.number_input("Amount", min_value=0.0, value=float(values["amount"]), format="%.2f")
    name_orig = st.text_input("Sender account (nameOrig)", value=values["nameOrig"])
    oldbalance_org = st.number_input("Sender balance before", min_value=0.0, value=float(values["oldbalanceOrg"]), format="%.2f")
    newbalance_orig = st.number_input("Sender balance after", min_value=0.0, value=float(values["newbalanceOrig"]), format="%.2f")
    name_dest = st.text_input("Receiver account (nameDest)", value=values["nameDest"])
    oldbalance_dest = st.number_input("Receiver balance before", min_value=0.0, value=float(values["oldbalanceDest"]), format="%.2f")
    newbalance_dest = st.number_input("Receiver balance after", min_value=0.0, value=float(values["newbalanceDest"]), format="%.2f")
    submitted = st.form_submit_button("Score transaction")

if submitted:
    txn = dict(
        step=int(step), type=txn_type, amount=float(amount),
        nameOrig=name_orig, oldbalanceOrg=float(oldbalance_org), newbalanceOrig=float(newbalance_orig),
        nameDest=name_dest, oldbalanceDest=float(oldbalance_dest), newbalanceDest=float(newbalance_dest),
    )
    result = scorer.score(txn)

    st.pyplot(render_gauge(result["fraud_probability"], result["risk_label"]))

    st.subheader("Top reasons")
    for feat in result["top_features"]:
        direction = "pushes toward fraud" if feat["contribution"] > 0 else "pushes toward legitimate"
        st.write(f"- `{feat['feature']}`: {feat['contribution']:+.4f} ({direction})")
