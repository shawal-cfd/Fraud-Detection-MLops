"""The costliest mistakes under the amount-aware policy."""

import pandas as pd

from fraud_detection.models import cost
from fraud_detection.models.bundle import FraudModel

SHOW = ["TransactionID", "TransactionAmt", "probability", "ProductCD", "past_txn_count",
        "amount_to_past_mean"]


def score(model: FraudModel, df: pd.DataFrame, fp_cost: float) -> pd.DataFrame:
    p = model.predict_proba(df[model.preprocessor.columns_])
    blocked = cost.amount_aware(p, df["TransactionAmt"], fp_cost) == cost.BLOCK
    return df.assign(probability=p, blocked=blocked)


def top_errors(scored: pd.DataFrame, n: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(false positives by confidence, missed fraud by amount)"""
    columns = [c for c in SHOW if c in scored]
    wrong_blocks = scored[scored["blocked"] & (scored["isFraud"] == 0)]
    missed = scored[~scored["blocked"] & (scored["isFraud"] == 1)]
    return (
        wrong_blocks.nlargest(n, "probability")[columns],
        missed.nlargest(n, "TransactionAmt")[columns],
    )


def by_group(scored: pd.DataFrame, group) -> pd.DataFrame:
    """Block rate on good transactions and miss rate on fraud, for each group."""
    fraud = scored["isFraud"] == 1
    return pd.DataFrame(
        {
            "rows": scored.groupby(group).size(),
            "good_blocked": scored[~fraud]["blocked"].groupby(group).mean(),
            "fraud_missed": 1 - scored[fraud]["blocked"].groupby(group).mean(),
        }
    )
