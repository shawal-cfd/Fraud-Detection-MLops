"""Train, calibrate and price a model. Both model types follow the same steps.

Validation is cut in half by time: the early half is for fitting choices (early stopping,
calibration, single threshold) and the late half is only for reporting. Test is never read.
"""

import argparse
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from fraud_detection.config import CostConfig, load_config
from fraud_detection.features.preprocess import build_preprocessor, split_xy
from fraud_detection.models import cost
from fraud_detection.models.bundle import CategoryEncoder, FraudModel
from fraud_detection.models.metrics import evaluate
from fraud_detection.models.train import HISTORY_FEATURES, load


def halve_by_time(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = df["TransactionDT"].sort_values().iloc[len(df) // 2]
    return df[df["TransactionDT"] < cutoff], df[df["TransactionDT"] >= cutoff]


def fit_model(train, early, kind: str, max_iter: int = 500) -> FraudModel:
    x_train, y_train = split_xy(train)
    x_early, y_early = split_xy(early)

    if kind == "lightgbm":
        preprocessor = CategoryEncoder().fit(x_train)
        classifier = lgb.LGBMClassifier(
            n_estimators=3000,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            metric="average_precision",
            random_state=42,
            verbose=-1,
        )
        classifier.fit(
            preprocessor.transform(x_train),
            y_train,
            eval_set=[(preprocessor.transform(x_early), y_early)],
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)],
        )
    else:
        preprocessor = build_preprocessor()
        classifier = LogisticRegression(class_weight="balanced", max_iter=max_iter)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # reported in main
            classifier.fit(preprocessor.fit_transform(x_train), y_train)

    calibrator = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    model = FraudModel(preprocessor, classifier, calibrator)
    calibrator.fit(model.raw_scores(x_early), y_early)
    return model


def report(model: FraudModel, early, late, costs: CostConfig) -> dict[str, float]:
    x_early, y_early = split_xy(early)
    x_late, y_late = split_xy(late)
    amount = late["TransactionAmt"].to_numpy(dtype=float)
    p = model.predict_proba(x_late)

    threshold = cost.best_threshold(
        y_early,
        model.predict_proba(x_early),
        early["TransactionAmt"],
        costs.false_positive,
    )
    policies = {
        "approve_all": cost.block_above(p, 1.0),
        "threshold_0.5": cost.block_above(p, 0.5),
        "single_threshold": cost.block_above(p, threshold),
        "amount_aware": cost.amount_aware(p, amount, costs.false_positive),
        "with_review": cost.three_way(p, amount, costs.false_positive, costs.review),
    }

    # Ranking metrics use raw scores, because calibration creates ties
    metrics = evaluate(y_late, model.raw_scores(x_late))
    metrics.pop("f2_threshold")
    metrics["brier"] = float(brier_score_loss(y_late, p))
    metrics["single_threshold_value"] = threshold
    for name, decisions in policies.items():
        total = cost.total_cost(y_late, amount, decisions, costs.false_positive, costs.review)
        metrics[f"cost_per_10k_{name}"] = total / len(late) * 10_000
    metrics["review_share"] = float((policies["with_review"] == cost.REVIEW).mean())
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["lightgbm", "logreg"], default="lightgbm")
    parser.add_argument("--rows", type=int, help="use only the newest N training rows")
    parser.add_argument("--max-iter", type=int, default=500, help="logreg only")
    parser.add_argument("--no-history", action="store_true")
    args = parser.parse_args()

    config = load_config()
    features = config.data.processed_dir.parent / "features"
    train, val = load(features / "train.parquet"), load(features / "val.parquet")
    if args.rows:
        train = train.tail(args.rows)
    if args.no_history:
        train = train.drop(columns=HISTORY_FEATURES)
        val = val.drop(columns=HISTORY_FEATURES)
    early, late = halve_by_time(val)

    name = f"{args.model}-costed" + ("-no-history" if args.no_history else "")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("fraud-detection")
    with mlflow.start_run(run_name=name):
        model = fit_model(train, early, args.model, args.max_iter)
        metrics = report(model, early, late, config.costs)
        if args.model == "lightgbm":
            metrics["best_iteration"] = float(model.classifier.best_iteration_)
        else:
            metrics["converged"] = float(model.classifier.n_iter_[0] < args.max_iter)

        path = Path("models") / f"{name}.joblib"
        path.parent.mkdir(exist_ok=True)
        joblib.dump(model, path)  # only load model files that you created yourself
        mlflow.log_params(
            {
                "model": args.model,
                "train_rows": len(train),
                "history_features": not args.no_history,
                "fp_cost": config.costs.false_positive,
                "review_cost": config.costs.review,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(path))

    for key, value in metrics.items():
        print(f"{key:32} {value:,.4f}")


if __name__ == "__main__":
    main()
