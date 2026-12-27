import numpy as np
import pandas as pd

from fraud_detection.config import CostConfig
from fraud_detection.models.costed import fit_model, halve_by_time, report
from fraud_detection.models.evaluate_test import render
from fraud_detection.monitoring import drift, errors


def frame(n: int = 6000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    y = (rng.random(n) < 0.1).astype(int)
    return pd.DataFrame(
        {
            "TransactionID": range(n),
            "TransactionDT": range(n),
            "TransactionAmt": rng.uniform(1, 500, n),
            "isFraud": y,
            "C1": y * 2 + rng.normal(size=n),
            "ProductCD": rng.choice(["W", "C"], n, p=[0.8, 0.2]),
        }
    )


def test_drift_errors_and_results(tmp_path):
    df = frame()
    train, val, test = df.iloc[:3000], df.iloc[3000:4500], df.iloc[4500:]
    early, late = halve_by_time(val)
    model = fit_model(train, early, "lightgbm")

    summary = drift.run(model, train, val, test, CostConfig(), tmp_path)
    assert (tmp_path / "features_perturbed.html").exists()
    assert "| perturbed |" in summary
    assert "ProductCD" in summary.split("**perturbed:**")[1]

    scored = errors.score(model, late, fp_cost=15)
    wrong_blocks, missed = errors.top_errors(scored)
    assert set(wrong_blocks["TransactionID"]) <= set(late.query("isFraud == 0")["TransactionID"])
    assert set(missed["TransactionID"]) <= set(late.query("isFraud == 1")["TransactionID"])
    assert len(errors.by_group(scored, scored["ProductCD"])) == 2

    metrics = report(model, early, test, CostConfig())
    assert "per 10,000 transactions" in render(metrics, metrics)
