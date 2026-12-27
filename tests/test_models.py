import numpy as np
import pandas as pd

from fraud_detection.models.metrics import best_f2, recall_at_fpr
from fraud_detection.models.train import build_model, fit_and_score


def test_perfect_ranking():
    y, scores = [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]
    assert recall_at_fpr(y, scores) == 1.0
    assert best_f2(y, scores) == (1.0, 0.8)


def test_recall_respects_false_positive_limit():
    # One legitimate row outranks the second fraud, and 1 of 2 is far above 1% FPR
    assert recall_at_fpr([0, 0, 1, 1], [0.1, 0.8, 0.5, 0.9]) == 0.5


def test_baseline_learns_a_simple_signal():
    rng = np.random.default_rng(0)
    y = (rng.random(600) < 0.1).astype(int)
    df = pd.DataFrame(
        {
            "TransactionID": range(600),
            "TransactionDT": range(600),
            "isFraud": y,
            "amount": (y * 3 + rng.normal(size=600)).astype(np.float32),
            "kind": rng.choice(["a", "b", None], 600),
        }
    )
    metrics = fit_and_score(df.iloc[:400], df.iloc[400:], build_model(100, min_frequency=5))
    assert metrics["pr_auc"] > 0.7
    assert metrics["converged"] == 1.0
