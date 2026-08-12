import joblib
import numpy as np
import pandas as pd

import sys
from pathlib import Path

root_path = Path(__file__).resolve().parent.parent
sys.path.append(str(root_path))
from config import MODEL_DIR, OUTPUT_DIR
from src.features import NUMERIC_FEATURES


def add_scores(df: pd.DataFrame, model_bundle: dict) -> pd.DataFrame:
    """Add anomaly score and an interpretable 0-100 risk score."""
    model = model_bundle["model"]
    scaler = model_bundle["scaler"]

    X = scaler.transform(df[NUMERIC_FEATURES])

    # Isolation Forest decision_function: larger values are more normal.
    normality = model.decision_function(X)

    # Convert to an anomaly-oriented percentile-like score.
    anomaly_strength = -normality
    rank_score = pd.Series(anomaly_strength).rank(pct=True).to_numpy()
    risk_score = np.round(rank_score * 100, 1)

    scored = df.copy()
    scored["anomaly_score"] = np.round(anomaly_strength, 4)
    scored["risk_score"] = risk_score
    scored["anomaly_flag"] = (model.predict(X) == -1).astype(int)

    # Create human-readable evidence flags for the UI/LLM.
    scored["evidence_large_amount"] = scored["amount_vs_customer_avg"] >= 5
    scored["evidence_income_ratio"] = scored["amount_to_income"] >= 1
    scored["evidence_cross_border"] = scored["cross_border"] == 1
    scored["evidence_rapid_activity"] = scored["rapid_transaction_count"] >= 4

    return scored.sort_values("risk_score", ascending=False).reset_index(drop=True)


def main() -> None:
    model_path = MODEL_DIR / "isolation_forest.joblib"
    feature_path = OUTPUT_DIR / "transaction_features.csv"

    bundle = joblib.load(model_path)
    featured = pd.read_csv(feature_path)

    scored = add_scores(featured, bundle)
    output = OUTPUT_DIR / "scored_transactions.csv"
    scored.to_csv(output, index=False)

    print(f"Saved scored transactions to {output}")
    print("\nTop 10 transactions:")
    print(
        scored[
            ["transaction_id", "customer_id", "amount", "risk_score", "anomaly_flag"]
        ].head(10).to_string(index=False)
    )


if __name__ == "__main__":
    main()
