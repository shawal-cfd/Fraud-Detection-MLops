import pandas as pd
import pytest

from fraud_detection.data.schema import validate_raw


def valid() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionDT": [10, 20],
            "TransactionAmt": [5.0, 9.5],
            "isFraud": [0, 1],
        }
    )


def test_valid_frame_passes():
    validate_raw(valid())


@pytest.mark.parametrize(
    "column, value",
    [("TransactionID", 2), ("TransactionAmt", -1.0), ("isFraud", 3), ("TransactionDT", None)],
)
def test_bad_value_is_rejected(column, value):
    df = valid()
    df.loc[0, column] = value
    with pytest.raises(ValueError):
        validate_raw(df)
