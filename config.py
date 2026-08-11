from pathlib import Path

# Central project paths. Keeping paths here makes the scripts easier to reuse.
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "outputs"

TRANSACTION_FILE = DATA_DIR / "synthetic_transactions.csv"
FEATURE_FILE = OUTPUT_DIR / "transaction_features.csv"
SCORED_FILE = OUTPUT_DIR / "scored_transactions.csv"
MODEL_FILE = MODEL_DIR / "isolation_forest.joblib"

RANDOM_STATE = 42
