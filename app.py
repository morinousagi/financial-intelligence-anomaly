import pandas as pd
import plotly.express as px
import streamlit as st

from config import MODEL_DIR, OUTPUT_DIR, TRANSACTION_FILE
from src.llm_client import build_evidence, generate_llm_narrative

st.set_page_config(
    page_title="Financial Intelligence AI",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 Financial Intelligence — AI Anomaly Triage")
st.caption(
    "Synthetic-data Demonstration: transaction behaviour → anomaly detection → "
    "risk priority score → analyst narrative"
)

@st.cache_data
def load_data() -> pd.DataFrame:
    path = OUTPUT_DIR / "scored_transactions.csv"
    if not path.exists():
        st.error("Scored data not found. Run the training and scoring scripts first.")
        st.stop()
    return pd.read_csv(path)


if not (MODEL_DIR / "isolation_forest.joblib").exists():
    st.warning(
        "The model has not been trained yet. Run: "
        "`python src/generate_data.py`, then "
        "`python src/train_anomaly_model.py`, then "
        "`python src/score_transactions.py`."
    )
    st.stop()

df = load_data()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Transactions", f"{len(df):,}")
col2.metric("Customers", f"{df['customer_id'].nunique():,}")
col3.metric("Flagged", f"{int(df['anomaly_flag'].sum()):,}")
col4.metric("Mean Risk", f"{df['risk_score'].mean():.1f}/100")

st.divider()

left, right = st.columns(2)

with left:
    fig = px.histogram(
        df,
        x="risk_score",
        nbins=20,
        title="Risk Score Distribution",
    )
    fig.update_layout(xaxis_title="Risk score", yaxis_title="Transactions")
    st.plotly_chart(fig, use_container_width=True)

with right:
    top_patterns = (
        df.groupby("synthetic_pattern", as_index=False)["risk_score"]
        .mean()
        .sort_values("risk_score", ascending=False)
    )
    fig = px.bar(
        top_patterns,
        x="synthetic_pattern",
        y="risk_score",
        title="Average Risk by Synthetic Pattern",
    )
    fig.update_layout(xaxis_title="", yaxis_title="Average risk")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("High-priority transactions")

top = df[
    [
        "transaction_id",
        "customer_id",
        "timestamp",
        "amount",
        "channel",
        "counterparty_country",
        "risk_score",
        "anomaly_flag",
    ]
].head(20)

st.dataframe(top, use_container_width=True, hide_index=True)

st.subheader("Investigation triage")

transaction_id = st.selectbox(
    "Select a transaction",
    options=top["transaction_id"].tolist(),
)

row = df[df["transaction_id"] == transaction_id].iloc[0]
evidence = build_evidence(row)

c1, c2, c3 = st.columns(3)
c1.metric("Risk score", f"{evidence['risk_score']}/100")
c2.metric("Amount", f"${evidence['amount']:,.2f}")
c3.metric("1-hour transaction count", evidence["rapid_transaction_count_1h"])

st.markdown("### Model evidence")

evidence_table = pd.DataFrame(
    {
        "Indicator": [
            "Amount vs customer average",
            "Amount / monthly income",
            "Cross-border",
            "Transaction type",
            "Channel",
            "Unique devices",
        ],
        "Value": [
            f"{evidence['amount_vs_customer_average']:.2f}x",
            f"{evidence['amount_to_monthly_income']:.2f}x",
            str(evidence["cross_border"]),
            evidence["transaction_type"],
            evidence["channel"],
            evidence["unique_devices"],
        ],
    }
)
st.table(evidence_table)

if st.button("Generate analyst narrative", type="primary"):
    with st.spinner("Generating evidence-grounded narrative..."):
        narrative = generate_llm_narrative(evidence)

    st.markdown("### Analyst narrative")
    st.info(narrative)

st.caption(
    "Demonstration only. The model prioritises unusual behaviour; it does not "
    "determine whether financial crime occurred."
)
