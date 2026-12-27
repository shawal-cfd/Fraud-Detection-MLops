"""History features that only look at strictly earlier transactions. Labels are never read."""

import numpy as np
import pandas as pd

DAY = 86_400
WINDOWS = {"txn_count_1h": 3_600, "txn_count_24h": DAY}
# Larger than any TransactionDT, so each account gets its own range of sort keys
STRIDE = 100_000_000


def account_codes(df: pd.DataFrame) -> np.ndarray:
    """Guess which rows share an account. -1 means unknown.

    D1 behaves like "days since the card was first seen", so day - D1 stays constant per card.
    This is an assumption about anonymised data, not a real card ID.
    """
    start_day = df["TransactionDT"] // DAY - df["D1"]
    keys = pd.DataFrame({"card": df["card1"], "addr": df["addr1"], "start": start_day})
    codes = keys.groupby(["card", "addr", "start"], sort=False, dropna=True).ngroup()
    return codes.fillna(-1).to_numpy(dtype=np.int64)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df, in the same row order, with the new columns."""
    times = df["TransactionDT"].to_numpy(dtype=np.int64)
    amounts = df["TransactionAmt"].to_numpy(dtype=float)
    codes = account_codes(df)

    # One sorted array ordered by account, then time
    keys = codes * STRIDE + times
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    totals = np.concatenate([[0.0], np.cumsum(amounts[order])])

    # side="left" stops before rows with the same timestamp, including the current row
    now = np.searchsorted(sorted_keys, keys, side="left")
    first = np.searchsorted(sorted_keys, codes * STRIDE, side="left")
    past = now - first
    known = codes >= 0

    new = {}
    for name, seconds in WINDOWS.items():
        start = np.searchsorted(sorted_keys, keys - seconds, side="left")
        new[name] = np.where(known, now - start, np.nan)

    past_sum = totals[now] - totals[first]
    past_mean = np.divide(past_sum, past, out=np.full(len(df), np.nan), where=past > 0)
    new["past_txn_count"] = np.where(known, past, np.nan)
    new["amount_to_past_mean"] = np.where(known, amounts / past_mean, np.nan)

    angle = 2 * np.pi * (times % DAY) / DAY
    new["hour_sin"] = np.sin(angle)
    new["hour_cos"] = np.cos(angle)

    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
