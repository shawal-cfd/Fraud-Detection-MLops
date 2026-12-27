"""Score Kaggle's unlabelled test file and write data/submission.csv. Run from the project root."""

import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fraud_detection.config import load_config
from fraud_detection.features.build import add_features
from fraud_detection.features.preprocess import split_xy
from fraud_detection.models.costed import halve_by_time
from fraud_detection.models.train import load

HISTORY = ["TransactionDT", "TransactionAmt", "card1", "addr1", "D1"]
NEW = ["txn_count_1h", "txn_count_24h", "past_txn_count", "amount_to_past_mean",
       "hour_sin", "hour_cos"]

config = load_config()
raw, processed = config.data.raw_dir, config.data.processed_dir
for name in ["test_transaction.csv", "test_identity.csv"]:
    if not (raw / name).exists():
        with zipfile.ZipFile(raw / "ieee-fraud-detection.zip") as archive:
            archive.extract(name, raw)

model = joblib.load("models/lightgbm-costed.joblib")  # only load files you created
columns = model.preprocessor.columns_

print("Building card history...")
past = [pd.read_parquet(processed / f"{n}.parquet", columns=HISTORY)
        for n in ["train", "val", "test"]]
new = pd.read_csv(raw / "test_transaction.csv", usecols=HISTORY)
history = add_features(pd.concat([*past, new], ignore_index=True)).tail(len(new))[NEW]
history = history.reset_index(drop=True)

identity = pd.read_csv(raw / "test_identity.csv")
identity.columns = identity.columns.str.replace("id-", "id_")  # Kaggle's test file uses hyphens

print("Predicting...")
results, start = [], 0
for chunk in pd.read_csv(raw / "test_transaction.csv", chunksize=50_000):
    extra = history.iloc[start : start + len(chunk)].reset_index(drop=True)
    start += len(chunk)
    df = chunk.reset_index(drop=True).merge(identity, on="TransactionID", how="left")
    df = pd.concat([df, extra], axis=1)
    missing = [c for c in columns if c not in df]
    if missing:
        raise SystemExit(f"columns the model needs are missing: {missing[:10]}")
    df = df.astype(dict.fromkeys(df.select_dtypes("float64").columns, np.float32))
    # Raw scores rank better than calibrated ones, which have ties
    results.append(pd.DataFrame(
        {"TransactionID": df["TransactionID"], "isFraud": model.raw_scores(df[columns])}
    ))
    print(f"  {start:,} rows")

submission = pd.concat(results, ignore_index=True)
target = processed.parent / "submission.csv"
submission.to_csv(target, index=False)
print(f"Wrote {len(submission):,} rows to {target}")

_, late = halve_by_time(load(processed.parent / "features" / "val.parquet"))
x, y = split_xy(late)
print(f"Compare Kaggle's score with your validation ROC-AUC: "
      f"{roc_auc_score(y, model.raw_scores(x)):.4f}")
