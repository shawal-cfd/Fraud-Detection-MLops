import numpy as np
import pandas as pd

from fraud_detection.features.build import add_features
from fraud_detection.features.preprocess import build_preprocessor, split_xy


def frame() -> pd.DataFrame:
    # One account with four transactions (two at the same second), plus one unknown account
    return pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5],
            "TransactionDT": [100_000, 101_000, 101_000, 180_000, 100_500],
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0, 50.0],
            "isFraud": [0, 0, 1, 0, 0],
            "card1": [1, 1, 1, 1, 2],
            "addr1": [5.0, 5.0, 5.0, 5.0, np.nan],
            "D1": [0.0, 0.0, 0.0, 1.0, 0.0],
            "ProductCD": ["W", "W", "C", "W", "C"],
        }
    )


def test_history_uses_only_earlier_rows():
    out = add_features(frame())
    assert out["txn_count_1h"].tolist()[:4] == [0, 1, 1, 0]
    assert out["txn_count_24h"].tolist()[:4] == [0, 1, 1, 3]
    assert out["amount_to_past_mean"].tolist()[1:4] == [2.0, 3.0, 2.0]
    assert np.isnan(out["amount_to_past_mean"][0])


def test_unknown_account_has_no_history():
    assert np.isnan(add_features(frame())["txn_count_24h"][4])


def test_future_rows_do_not_change_the_past():
    full = add_features(frame())
    early = add_features(frame().query("TransactionDT < 180000"))
    pd.testing.assert_frame_equal(full.loc[early.index], early)


def test_labels_do_not_affect_features():
    flipped = frame().assign(isFraud=1)
    pd.testing.assert_frame_equal(
        add_features(frame()).drop(columns="isFraud"),
        add_features(flipped).drop(columns="isFraud"),
    )


def test_preprocessor_handles_unseen_category_and_missing_values():
    x, _ = split_xy(add_features(frame()))
    prep = build_preprocessor(min_frequency=1).fit(x)
    result = prep.transform(x.assign(ProductCD="NEW"))
    assert len(result) == len(x)
    assert not np.isnan(result).any()
