# Financial Intelligence Anomaly Detection 

**>> Repo Status: Incomplete - validation-in-progress <<**

...

This project was developed using prompt engineering techniques with **ChatGPT**.

A demonstration of an **AI-assisted financial intelligence workflow**:

**Synthetic transactions → feature engineering → ML anomaly detection → risk score → LLM-assisted analyst narrative → Streamlit dashboard**

> This project uses fully synthetic data and is intended for technical demonstration only. It is not a real AML/compliance system and does not make legal or investigative determinations.

## What this demonstrates

- Synthetic financial transaction generation
- Transaction-level and customer-level behavioral features
- Unsupervised anomaly detection with Isolation Forest
- Explainable risk scoring
- Analyst-oriented case prioritization
- LLM-assisted narrative generation from structured evidence
- Streamlit UI for investigation triage
- Reproducible Python pipeline suitable for GitHub/Hugging Face deployment

## Architecture

```text
Synthetic transactions
        |
Feature engineering
        |
Isolation Forest
        |
Anomaly probability + risk score
        |
Top suspicious transactions/customers
        |
Structured evidence
        |
LLM analyst narrative
        |
Streamlit dashboard
```

## Important design choice

The ML model does **not** decide that a transaction is criminal or that a customer is guilty.

It identifies unusual behavior and produces a prioritization score. The LLM only converts structured model evidence into an analyst-readable narrative. Human review remains necessary.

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

## Quick start

### 1. Create an environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate synthetic data

```bash
python src/generate_data.py
```

### 4. Train the anomaly model

```bash
python src/train_anomaly_model.py
```

### 5. Score transactions

```bash
python src/score_transactions.py
```

### 6. Run the Streamlit dashboard

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit.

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
