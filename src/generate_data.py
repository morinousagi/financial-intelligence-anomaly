from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_DIR, RANDOM_STATE


def generate_transactions(
    n_customers: int = 500,
    n_transactions: int = 12000,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate a realistic-looking but entirely synthetic transaction dataset.

    A small fraction of transactions are deliberately generated with unusual
    behavioral patterns so that an unsupervised anomaly detector has something
    meaningful to surface.
    """
    rng = np.random.default_rng(seed)

    customer_ids = np.array([f"C{i:04d}" for i in range(1, n_customers + 1)])
    countries = np.array(["SG", "MY", "HK", "GB", "US", "AU"])
    channels = np.array(["mobile", "web", "branch", "atm"])
    transaction_types = np.array(["transfer", "card", "cash_deposit", "cash_withdrawal"])

    # Assign each customer a home country and baseline spending behavior.
    customer_country = rng.choice(
        countries,
        size=n_customers,
        p=[0.45, 0.15, 0.10, 0.10, 0.10, 0.10],
    )
    customer_income = rng.lognormal(mean=np.log(4500), sigma=0.45, size=n_customers)

    customer_table = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "home_country": customer_country,
            "monthly_income": customer_income,
        }
    )

    customer_idx = rng.integers(0, n_customers, size=n_transactions)

    # Random dates over roughly six months.
    start = pd.Timestamp("2026-01-01")
    dates = start + pd.to_timedelta(
        rng.integers(0, 180 * 24 * 60, size=n_transactions), unit="m"
    )

    amounts = rng.lognormal(mean=np.log(180), sigma=1.0, size=n_transactions)
    amounts = np.clip(amounts, 5, 15000)

    df = pd.DataFrame(
        {
            "transaction_id": [f"T{i:07d}" for i in range(1, n_transactions + 1)],
            "customer_id": customer_ids[customer_idx],
            "timestamp": dates,
            "amount": amounts,
            "channel": rng.choice(channels, size=n_transactions, p=[0.55, 0.25, 0.10, 0.10]),
            "transaction_type": rng.choice(
                transaction_types,
                size=n_transactions,
                p=[0.50, 0.30, 0.10, 0.10],
            ),
            "counterparty_country": rng.choice(
                countries,
                size=n_transactions,
                p=[0.45, 0.15, 0.10, 0.10, 0.10, 0.10],
            ),
            "device_id": rng.integers(1000, 1300, size=n_transactions),
        }
    )

    df = df.merge(customer_table, on="customer_id", how="left")

    # Inject several unusual patterns. These are labels only for validation;
    # the anomaly model below will NOT use them during training.
    anomaly_count = int(n_transactions * 0.04)
    anomaly_idx = rng.choice(df.index, size=anomaly_count, replace=False)
    df["synthetic_pattern"] = "normal"

    groups = np.array_split(anomaly_idx, 4)

    # 1. Very large transactions relative to the customer's normal income.
    df.loc[groups[0], "amount"] = rng.uniform(6000, 15000, len(groups[0]))
    df.loc[groups[0], "synthetic_pattern"] = "large_amount"

    # 2. Cross-border transactions.
    df.loc[groups[1], "counterparty_country"] = rng.choice(
        ["HK", "GB", "US"], size=len(groups[1])
    )
    df.loc[groups[1], "amount"] = rng.uniform(1000, 8000, len(groups[1]))
    df.loc[groups[1], "synthetic_pattern"] = "cross_border"

    # 3. Activity concentrated through an unusual channel.
    df.loc[groups[2], "channel"] = "atm"
    df.loc[groups[2], "amount"] = rng.uniform(1500, 9000, len(groups[2]))
    df.loc[groups[2], "synthetic_pattern"] = "unusual_channel"

    # 4. Rapid bursts of transactions.
    burst_times = pd.Timestamp("2026-06-15") + pd.to_timedelta(
        rng.integers(0, 60, len(groups[3])), unit="m"
    )
    df.loc[groups[3], "timestamp"] = burst_times
    df.loc[groups[3], "amount"] = rng.uniform(500, 5000, len(groups[3]))
    df.loc[groups[3], "synthetic_pattern"] = "rapid_burst"

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df[
        [
            "transaction_id",
            "customer_id",
            "timestamp",
            "amount",
            "channel",
            "transaction_type",
            "counterparty_country",
            "device_id",
            "home_country",
            "monthly_income",
            "synthetic_pattern",
        ]
    ]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_transactions()
    output = DATA_DIR / "synthetic_transactions.csv"
    df.to_csv(output, index=False)

    print(f"Saved {len(df):,} transactions to {output}")
    print("\nSynthetic pattern counts:")
    print(df["synthetic_pattern"].value_counts())


if __name__ == "__main__":
    main()
