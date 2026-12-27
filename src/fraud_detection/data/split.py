import pandas as pd


def time_based_split(
    df: pd.DataFrame, train: float, val: float, time_col: str = "TransactionDT"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, val, test), oldest rows first, never splitting a timestamp."""
    # Sort oldest to newest (sort_values returns a copy, so df is not modified)
    df_sorted = df.sort_values(time_col, kind="stable").reset_index(drop=True)
    times = df_sorted[time_col]

    # Read the timestamp found at each boundary position
    n = len(df_sorted)
    train_cutoff = times.iloc[int(n * train)]
    val_cutoff = times.iloc[int(n * (train + val))]

    # Select by time, not position, so equal timestamps stay together
    train_df = df_sorted[times < train_cutoff].copy()
    val_df = df_sorted[(times >= train_cutoff) & (times < val_cutoff)].copy()
    test_df = df_sorted[times >= val_cutoff].copy()

    return train_df, val_df, test_df
