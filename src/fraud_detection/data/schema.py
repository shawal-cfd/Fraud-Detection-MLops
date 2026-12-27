"""Column-wise checks for the raw table.

Pydantic is kept for API requests: validating ~590k rows one object at a time is needlessly slow.
"""

import pandas as pd

REQUIRED = ["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]


def validate_raw(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if df[REQUIRED].isna().any().any():
        raise ValueError("nulls in required columns")
    if df["TransactionID"].duplicated().any():
        raise ValueError("duplicate TransactionID")
    if (df["TransactionAmt"] <= 0).any():
        raise ValueError("TransactionAmt must be positive")
    if not df["isFraud"].isin([0, 1]).all():
        raise ValueError("isFraud must be 0 or 1")
