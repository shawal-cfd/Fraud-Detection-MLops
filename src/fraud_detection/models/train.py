"""Train the Logistic Regression baseline and log it to MLflow. Never reads the test split."""

import argparse
import warnings
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraud_detection.config import load_config
from fraud_detection.features.preprocess import build_preprocessor, split_xy
from fraud_detection.models.metrics import evaluate

HISTORY_FEATURES = ["txn_count_1h", "txn_count_24h", "past_txn_count", "amount_to_past_mean"]


def load(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    # Half the memory of float64, which matters with hundreds of columns
    wide = df.select_dtypes("float64").columns
    return df.astype(dict.fromkeys(wide, np.float32))


def build_model(max_iter: int, min_frequency: int = 100) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor(min_frequency)),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=max_iter)),
        ]
    )


def fit_and_score(train: pd.DataFrame, val: pd.DataFrame, model: Pipeline) -> dict[str, float]:
    x_train, y_train = split_xy(train)
    x_val, y_val = split_xy(val)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # recorded as a metric instead
        model.fit(x_train, y_train)

    classifier = model.named_steps["classifier"]
    metrics = evaluate(y_val, model.predict_proba(x_val)[:, 1])
    metrics["iterations"] = float(classifier.n_iter_[0])
    metrics["converged"] = float(classifier.n_iter_[0] < classifier.max_iter)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, help="use only the newest N training rows")
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--no-history", action="store_true", help="drop the card history features")
    args = parser.parse_args()

    features = load_config().data.processed_dir.parent / "features"
    train, val = load(features / "train.parquet"), load(features / "val.parquet")
    if args.rows:
        train = train.tail(args.rows)
    if args.no_history:
        train = train.drop(columns=HISTORY_FEATURES)
        val = val.drop(columns=HISTORY_FEATURES)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("fraud-detection")
    name = "logreg-no-history" if args.no_history else "logreg"
    with mlflow.start_run(run_name=name):
        model = build_model(args.max_iter)
        mlflow.log_params(
            {
                "model": "logistic_regression",
                "class_weight": "balanced",
                "max_iter": args.max_iter,
                "train_rows": len(train),
                "history_features": not args.no_history,
                "min_frequency": 100,
            }
        )
        metrics = fit_and_score(train, val, model)
        mlflow.log_metrics(metrics)
        # cloudpickle: only load model files that you created yourself
        mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")

    for key, value in metrics.items():
        print(f"{key:20} {value:.4f}")


if __name__ == "__main__":
    main()
