import pandas as pd

import sys
from pathlib import Path
root_path = Path(__file__).resolve().parent.parent
sys.path.append(str(root_path))
from src.generate_data import generate_transactions
from src.features import build_features
from src.score_transactions import add_scores

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def test_synthetic_data_shape():
    df = generate_transactions(n_customers=20, n_transactions=100, seed=123)
    assert len(df) == 100
    assert {"transaction_id", "customer_id", "amount"}.issubset(df.columns)


def test_feature_generation():
    df = generate_transactions(n_customers=20, n_transactions=100, seed=123)
    featured = build_features(df)
    assert "amount_vs_customer_avg" in featured.columns
    assert featured["amount_vs_customer_avg"].notna().all()


def test_scoring_produces_risk_scores():
    df = generate_transactions(n_customers=20, n_transactions=100, seed=123)
    featured = build_features(df)

    feature_names = [
        "amount",
        "amount_to_income",
        "hour",
        "is_weekend",
        "cross_border",
        "customer_tx_count",
        "customer_avg_amount",
        "customer_amount_std",
        "amount_vs_customer_avg",
        "unique_counterparties",
        "unique_devices",
        "rapid_transaction_count",
    ]

    scaler = StandardScaler()
    X = scaler.fit_transform(featured[feature_names])

    model = IsolationForest(contamination=0.04, random_state=123)
    model.fit(X)

    scored = add_scores(
        featured,
        {"model": model, "scaler": scaler, "features": feature_names},
    )

    assert scored["risk_score"].between(0, 100).all()
    assert "anomaly_flag" in scored.columns
