import numpy as np
import pandas as pd

from fraud_detection.config import CostConfig
from fraud_detection.models import cost
from fraud_detection.models.costed import fit_model, halve_by_time, report


def test_amount_aware_is_stricter_for_large_amounts():
    decisions = cost.amount_aware([0.1, 0.1], [10, 1000], fp_cost=15)
    assert decisions.tolist() == [cost.APPROVE, cost.BLOCK]


def test_three_way_picks_cheapest_action():
    decisions = cost.three_way([0.001, 0.3, 0.99], [100, 100, 100], fp_cost=15, review_cost=3)
    assert decisions.tolist() == [cost.APPROVE, cost.REVIEW, cost.BLOCK]


def test_total_cost():
    decisions = np.array([cost.APPROVE, cost.BLOCK, cost.REVIEW, cost.BLOCK])
    total = cost.total_cost([1, 0, 1, 1], [100, 50, 70, 90], decisions, 15, 3)
    assert total == 100 + 15 + 3


def test_both_models_run_end_to_end():
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.1).astype(int)
    df = pd.DataFrame(
        {
            "TransactionID": range(3000),
            "TransactionDT": range(3000),
            "TransactionAmt": rng.uniform(1, 500, 3000),
            "isFraud": y,
            "signal": y * 3 + rng.normal(size=3000),
            "kind": rng.choice(["a", "b", None], 3000),
        }
    )
    train, val = df.iloc[:2000], df.iloc[2000:]
    early, late = halve_by_time(val)
    for kind in ["lightgbm", "logreg"]:
        model = fit_model(train, early, kind)
        metrics = report(model, early, late, CostConfig())
        assert metrics["cost_per_10k_amount_aware"] < metrics["cost_per_10k_approve_all"]
        assert 0 <= model.predict_proba(late.assign(kind="unseen")).max() <= 1
