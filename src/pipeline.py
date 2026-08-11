import pandas as pd
import joblib

from config import MODEL_DIR, OUTPUT_DIR, TRANSACTION_FILE
from src.features import build_features
from src.score_transactions import add_scores


def run_pipeline() -> pd.DataFrame:
    """Run feature generation and anomaly scoring from the source CSV."""
    df = pd.read_csv(TRANSACTION_FILE)
    featured = build_features(df)

    bundle = joblib.load(MODEL_DIR / "isolation_forest.joblib")
    scored = add_scores(featured, bundle)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scored.to_csv(OUTPUT_DIR / "scored_transactions.csv", index=False)

    return scored
