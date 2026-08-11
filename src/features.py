import numpy as np
import pandas as pd


NUMERIC_FEATURES = [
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


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create behavioral features used by the anomaly detector.

    All features are derived from transaction records. No synthetic pattern
    label is used, keeping the anomaly detection task unsupervised.
    """
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])

    work["hour"] = work["timestamp"].dt.hour
    work["is_weekend"] = (work["timestamp"].dt.dayofweek >= 5).astype(int)
    work["cross_border"] = (
        work["counterparty_country"] != work["home_country"]
    ).astype(int)

    work["amount_to_income"] = work["amount"] / work["monthly_income"].clip(lower=1)

    customer_stats = work.groupby("customer_id").agg(
        customer_tx_count=("transaction_id", "count"),
        customer_avg_amount=("amount", "mean"),
        customer_amount_std=("amount", "std"),
        unique_counterparties=("counterparty_country", "nunique"),
        unique_devices=("device_id", "nunique"),
    )

    work = work.join(customer_stats, on="customer_id")

    work["customer_amount_std"] = work["customer_amount_std"].fillna(0)
    work["amount_vs_customer_avg"] = (
        work["amount"] / work["customer_avg_amount"].clip(lower=1)
    )

    # Count transactions within a one-hour rolling window for each customer.
    work = work.sort_values(["customer_id", "timestamp"])
    work["rapid_transaction_count"] = (
        work.groupby("customer_id", group_keys=False)
        .apply(
            lambda g: (
                g.set_index("timestamp")["transaction_id"]
                .rolling("1h")
                .count()
                .to_numpy()
            ),
            include_groups=False,
        )
        .explode()
        .astype(float)
        .to_numpy()
    )

    work["rapid_transaction_count"] = work["rapid_transaction_count"].fillna(1)

    # Replace numerical infinities produced by unusual synthetic values.
    work[NUMERIC_FEATURES] = (
        work[NUMERIC_FEATURES]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    return work.reset_index(drop=True)
