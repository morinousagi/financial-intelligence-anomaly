import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import sys
from pathlib import Path

# Calculate the root path (2 levels up from this file) for config.py
root_path = Path(__file__).resolve().parent.parent
sys.path.append(str(root_path))

from config import MODEL_DIR, OUTPUT_DIR, RANDOM_STATE, TRANSACTION_FILE
from src.features import NUMERIC_FEATURES, build_features


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRANSACTION_FILE)
    featured = build_features(df)

    X = featured[NUMERIC_FEATURES]

    # Isolation Forest is appropriate here because we demonstrate
    # unsupervised anomaly detection without using synthetic labels.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=250,
        contamination=0.04,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    bundle = {
        "model": model,
        "scaler": scaler,
        "features": NUMERIC_FEATURES,
    }
    joblib.dump(bundle, MODEL_DIR / "isolation_forest.joblib")

    featured.to_csv(OUTPUT_DIR / "transaction_features.csv", index=False)

    print("Model trained successfully.")
    print(f"Features: {len(NUMERIC_FEATURES)}")
    print(f"Saved model to: {MODEL_DIR / 'isolation_forest.joblib'}")


if __name__ == "__main__":
    main()
