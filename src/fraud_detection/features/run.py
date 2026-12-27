"""Add features to the three splits and save them to data/features."""

import pandas as pd

from fraud_detection.config import load_config
from fraud_detection.features.build import add_features

SPLITS = ["train", "val", "test"]


def main() -> None:
    processed = load_config().data.processed_dir
    out = processed.parent / "features"
    out.mkdir(parents=True, exist_ok=True)

    # Joined so that val and test rows can see earlier history, as they would in production
    parts = [pd.read_parquet(processed / f"{name}.parquet") for name in SPLITS]
    df = add_features(pd.concat(parts, ignore_index=True))

    start = 0
    for name, part in zip(SPLITS, parts, strict=True):
        chunk = df.iloc[start : start + len(part)]
        start += len(part)
        chunk.to_parquet(out / f"{name}.parquet", index=False)
        with_history = (chunk["past_txn_count"] > 0).mean()
        print(f"{name:5} rows={len(chunk):>7,} with_history={with_history:.1%}")


if __name__ == "__main__":
    main()
