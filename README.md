# Financial Intelligence Anomaly Detection 

**>> Repo Status: Incomplete - validation-in-progress <<**

...

This project was developed using prompt engineering techniques with **ChatGPT**.

A demonstration of an **AI-assisted financial intelligence workflow**:

**Synthetic transactions → feature engineering → ML anomaly detection → risk score → LLM-assisted analyst narrative → Streamlit dashboard**

> This project uses fully synthetic data and is intended for technical demonstration only. It is not a real AML/compliance system and does not make legal or investigative determinations.

## About this demonstration

- Synthetic financial transaction generation
- Transaction-level and customer-level behavioral features
- Unsupervised anomaly detection with Isolation Forest
- Explainable risk scoring
- Analyst-oriented case prioritization
- LLM-assisted narrative generation from structured evidence
- Streamlit UI for investigation triage
- Reproducible Python pipeline suitable for GitHub/Hugging Face deployment

The ML model does **not** decide that a transaction is criminal or that a customer is guilty.

It identifies unusual behavior and produces a prioritization score. The LLM only converts structured model evidence into an analyst-readable narrative. Human review remains necessary.

## Architecture

```text
Synthetic transactions
        |
Feature engineering
        |
Isolation Forest
        |
Anomaly probability + risk-prioritisation score
        |
Top suspicious transactions/customers
        |
Structured evidence
        |
LLM analyst narrative
        |
Streamlit dashboard
```

## Project structure

```text
financial-intelligence-anomaly/
├── app.py
├── config.py
├── requirements.txt
├── Dockerfile
├── .gitignore
├── data/
│   └── synthetic_transactions.csv
├── models/
├── outputs/
├── src/
│   ├── __init__.py
│   ├── generate_data.py
│   ├── features.py
│   ├── train_anomaly_model.py
│   ├── score_transactions.py
│   ├── llm_client.py
│   └── pipeline.py
└── tests/
    └── test_pipeline.py
```

## Workflow

### 1. Create an environment & Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate synthetic data

```bash
python src/generate_data.py
```
- Output: data/synthetic_transactions.csv

        transaction_id
        customer_id
        timestamp
        amount
        channel
        transaction_type
        counterparty_country
        device_id
        home_country
        monthly_income
        synthetic_pattern   # Inject several unusual patterns, labels used for validation only.

### 3. Feature engineering

- features.py: `build_features()` creates behavioral features used by the anomaly detector.

        NUMERIC_FEATURES = [
        "amount",                       # Transaction amount
        "amount_to_income",             # Amount relative to income
        "hour",
        "is_weekend",
        "cross_border",                 # Cross-border indicator
        "customer_tx_count",            # Customer activity
        "customer_avg_amount",
        "customer_amount_std",
        "amount_vs_customer_avg",
        "unique_counterparties",
        "unique_devices",               # Device behaviour
        "rapid_transaction_count",      # Count tx within a 1-hour rolling window for each customer
        ]

### 4. Train the anomaly model

```bash
python src/train_anomaly_model.py
```
- IsolationForest model for unsupervised anomaly detection - model learns what normal-looking behaviour looks like and identifies observations that are statistically unusual.

        model = IsolationForest(
                n_estimators=250,
                contamination=0.04,
                random_state=RANDOM_STATE,
                n_jobs=-1,
        )

- Output: models/isolation_forest.joblib

### 5. Score transactions

```bash
python src/score_transactions.py
```

- Isolation Forest decision_function --> larger values are more normal.
  
  `normality = model.decision_function(X)`

- Convert to an anomaly-oriented percentile-like score - a simple 0–100 risk-prioritisation score (not a regulatory risk score).
- Output: outputs/scored_transactions.csv

        Top 10 transactions:
        transaction_id customer_id       amount  risk_score  anomaly_flag
        T0005844       C0132 12644.580740       100.0             1
        T0003194       C0444 13853.416483       100.0             1
        T0010025       C0395 14564.598494       100.0             1
        T0011053       C0137 13811.984529       100.0             1
        T0000405       C0082 13243.799632       100.0             1
        T0008878       C0374 14996.821964       100.0             1
        T0003833       C0258 13438.464266       100.0             1
        T0005486       C0131 13143.832066        99.9             1
        T0009246       C0132 13008.909794        99.9             1
        T0006376       C0404  9996.934155        99.9             1

### 6. Narrative - non-LLM and LLM prompt

- llm_client.py
  - `build_evidence()`: Convert a scored transaction into structured evidence for an LLM.
    
        Risk score: 97.8
        Amount: $9,800
        Customer average: $140
        Amount / average: 70x
        Cross-border: Yes
        1-hour transactions: 6
        Unique devices: 3

  - `fallback_narrative()`: Produce a transparent non-LLM narrative when no API is configured.
  
  - `generate_llm_narrative()`: Generate an analyst-style narrative using Hugging Face when configured. The prompt deliberately contains only structured evidence generated by the pipeline, reducing the chance that the LLM invents transaction facts.

        You are assisting a financial intelligence analyst. Write a concise investigation-triage narrative from the structured evidence below.
        Rules:
        Do not invent facts.
        Do not accuse the customer of a crime.
        Distinguish observations from conclusions.
        Explain why the transaction may deserve review.
        Recommend human review.

### 7. Run the Streamlit dashboard

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit.



## Demo flow

1. Open the dashboard.
2. Show the risk distribution.
3. Select a high-risk transaction/customer.
4. Show the evidence behind the score.
5. Generate the analyst narrative.
6. Explain that the LLM is grounded only in structured evidence produced by the pipeline.

## Limitations and future work

- Synthetic data is not representative of real financial crime patterns.
- Isolation Forest is an unsupervised prioritization model, not a fraud/AML classifier.
- The risk score is a demonstration score, not a regulatory risk rating.
- More sophisticated graph/network analysis could identify transaction rings.
- Temporal sequence models could model customer behavior over time.
- Entity resolution could link accounts, companies, devices and counterparties.
- Production systems would require governance, auditability, access controls, validation, monitoring and human review.


## Optional LLM configuration

The application works without an LLM by using a deterministic fallback narrative.

To enable an LLM through the Hugging Face Inference API, set:

```text
HF_TOKEN=your_token
HF_MODEL=Qwen/Qwen2.5-0.5B-Instruct
```

Do **not** commit API tokens to GitHub.

Windows PowerShell:

```powershell
$env:HF_TOKEN="your_token"
$env:HF_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
streamlit run app.py
```

Linux/macOS:

```bash
export HF_TOKEN="your_token"
export HF_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
streamlit run app.py
```

The exact availability of hosted models/providers can change. If the configured model is unavailable, the application falls back to the deterministic narrative.