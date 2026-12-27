import pandas as pd
import pytest

from fraud_detection.data.split import time_based_split


@pytest.fixture
def frame() -> pd.DataFrame:
    # 100 rows in shuffled order, with every timestamp shared by three or four rows
    times = [(i * 37 % 100) // 3 for i in range(100)]
    return pd.DataFrame({"TransactionID": range(100), "TransactionDT": times})


def test_splits_are_strictly_ordered_in_time(frame):
    train, val, test = time_based_split(frame, 0.70, 0.15)
    assert train["TransactionDT"].max() < val["TransactionDT"].min()
    assert val["TransactionDT"].max() < test["TransactionDT"].min()


def test_every_row_appears_exactly_once(frame):
    parts = time_based_split(frame, 0.70, 0.15)
    ids = pd.concat(parts)["TransactionID"]
    assert sorted(ids) == list(range(100))


def test_sizes_are_close_to_requested(frame):
    train, val, test = time_based_split(frame, 0.70, 0.15)
    assert abs(len(train) - 70) <= 4
    assert abs(len(val) - 15) <= 4
    assert abs(len(test) - 15) <= 4


def test_input_is_not_modified(frame):
    before = frame.copy()
    time_based_split(frame, 0.70, 0.15)
    pd.testing.assert_frame_equal(frame, before)
