"""Join, validate, split by time and save as Parquet."""

from pathlib import Path

import pandas as pd

from fraud_detection.config import Config, load_config
from fraud_detection.data.schema import validate_raw
from fraud_detection.data.split import time_based_split


def load_raw(raw_dir: Path) -> pd.DataFrame:
    transactions = pd.read_csv(raw_dir / "train_transaction.csv")
    identity = pd.read_csv(raw_dir / "train_identity.csv")
    return transactions.merge(identity, on="TransactionID", how="left", validate="one_to_one")


def ingest(config: Config) -> None:
    df = load_raw(config.data.raw_dir)
    validate_raw(df)
    parts = time_based_split(df, config.split.train, config.split.val)

    out = config.data.processed_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, part in zip(["train", "val", "test"], parts, strict=True):
        part.to_parquet(out / f"{name}.parquet", index=False)
        print(
            f"{name:5} rows={len(part):>7,} fraud={part['isFraud'].mean():.3%} "
            f"DT={part['TransactionDT'].min()}..{part['TransactionDT'].max()}"
        )


if __name__ == "__main__":
    ingest(load_config())
