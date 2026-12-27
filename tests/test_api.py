import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_detection.api.main import create_app
from fraud_detection.api.schema import Transaction
from fraud_detection.api.service import HistoryStore, thresholds
from fraud_detection.config import CostConfig
from fraud_detection.features.build import add_features
from fraud_detection.models import cost
from fraud_detection.models.costed import fit_model, halve_by_time


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    n = 3000
    y = (rng.random(n) < 0.1).astype(int)
    df = add_features(
        pd.DataFrame(
            {
                "TransactionID": range(n),
                "TransactionDT": np.arange(n) * 100,
                "TransactionAmt": rng.uniform(1, 500, n),
                "isFraud": y,
                "card1": rng.integers(1, 20, n).astype(float),
                "addr1": 1.0,
                "D1": 0.0,
                "ProductCD": rng.choice(["W", "C"], n),
                "C1": y * 3 + rng.normal(size=n),
            }
        )
    )
    early, late = halve_by_time(df.iloc[2000:])
    return fit_model(df.iloc[:2000], early, "lightgbm")


@pytest.fixture
def client(model):
    with TestClient(create_app(model, CostConfig())) as test_client:
        yield test_client


BODY = {"TransactionDT": 500_000, "TransactionAmt": 120.0, "card1": 3, "addr1": 1, "D1": 0}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_decision_and_three_reasons(client):
    response = client.post("/predict", json=BODY | {"features": {"C1": 4.0}})
    assert response.status_code == 200, response.text
    result = response.json()
    assert 0 <= result["fraud_probability"] <= 1
    assert result["decision"] in {"approve", "review", "block"}
    assert len(result["reasons"]) == 3


def test_missing_optional_fields_are_accepted(client):
    body = {"TransactionDT": 1, "TransactionAmt": 5}
    assert client.post("/predict", json=body).status_code == 200


@pytest.mark.parametrize(
    "change",
    [
        {"TransactionAmt": -1},
        {"isFraud": 1},
        {"features": {"nonsense": 1}},
        {"features": {"txn_count_1h": 0}},
        {"features": {"C1": "text"}},
    ],
)
def test_bad_input_is_rejected(client, change):
    assert client.post("/predict", json=BODY | change).status_code == 422


def test_history_counts_only_earlier_requests(client):
    scorer = client.app.state.scorer
    seen = []
    original = scorer.history.features

    def spy(t):
        out = original(t)
        seen.append(out["past_txn_count"])
        return out

    scorer.history.features = spy
    for dt in [500_000, 500_060, 400_000]:  # the last one arrives late
        client.post("/predict", json=BODY | {"TransactionDT": dt, "D1": dt // 86_400 - 5})
    assert seen == [0, 1, 0]


@pytest.mark.parametrize("amount", [2, 10, 100, 5000])
def test_thresholds_match_the_decision_rule(amount):
    costs = CostConfig()
    cut = thresholds(amount, costs)
    for p in np.linspace(0.0005, 0.9995, 1000):
        action = cost.three_way([p], [amount], costs.false_positive, costs.review)[0]
        if p > cut.block_above:
            assert action == cost.BLOCK
        elif cut.review_above is not None and p > cut.review_above:
            assert action == cost.REVIEW
        else:
            assert action == cost.APPROVE


@pytest.mark.parametrize("product", ["W", "C", "unseen", None])
def test_fast_path_matches_the_training_preprocessor(model, client, product):
    body = BODY | {"ProductCD": product, "features": {"C1": 1.5}}
    served = client.post("/predict", json=body).json()["fraud_probability"]
    row = pd.DataFrame([body | body["features"]]).drop(columns="features")
    x = add_features(row.astype({"card1": float, "addr1": float, "D1": float}))
    x["ProductCD"] = x["ProductCD"].astype(object)
    for column in x.select_dtypes("number"):
        x[column] = x[column].astype(np.float32)
    assert served == pytest.approx(float(model.predict_proba(x)[0]))


def test_serving_history_matches_training_features():
    rng = np.random.default_rng(1)
    times = np.sort(rng.integers(0, 200_000, 60))
    amounts = rng.uniform(1, 100, 60)
    frame = pd.DataFrame({"TransactionDT": times, "TransactionAmt": amounts})
    frame["card1"], frame["addr1"] = 1.0, 1.0
    frame["D1"] = times // 86_400  # one account
    expected = add_features(frame)

    store = HistoryStore()
    for i, row in enumerate(frame.itertuples()):
        got = store.features(
            Transaction(
                TransactionDT=row.TransactionDT,
                TransactionAmt=row.TransactionAmt,
                card1=1,
                addr1=1,
                D1=row.D1,
            )
        )
        for name, value in got.items():
            assert value == pytest.approx(expected[name].iloc[i], nan_ok=True)
