"""Evidently drift reports. Uses no labels, so it can look at the test window."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from fraud_detection.config import load_config
from fraud_detection.models import cost
from fraud_detection.models.bundle import FraudModel
from fraud_detection.models.costed import halve_by_time
from fraud_detection.models.train import load

SCORE = "fraud_probability"
# Always monitored, because the perturbed batch changes them
WATCHED = ["TransactionAmt", "amount_to_past_mean", "ProductCD", "C1"]
THRESHOLD = 0.1  # drift distance at or above this counts as drifted


def top_features(model: FraudModel, n: int = 30) -> list[str]:
    gain = model.classifier.booster_.feature_importance(importance_type="gain")
    return [model.preprocessor.columns_[i] for i in np.argsort(-gain)[:n]]


def perturb(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """A made-up bad day: amounts triple, one product takes over, a count field goes missing."""
    out = df.copy()
    rng = np.random.default_rng(seed)
    for column in ["TransactionAmt", "amount_to_past_mean"]:
        if column in out:
            out[column] = out[column] * 3
    if "ProductCD" in out:
        out.loc[rng.random(len(out)) < 0.6, "ProductCD"] = "C"
    if "C1" in out:
        out.loc[rng.random(len(out)) < 0.5, "C1"] = np.nan
    return out


def compare(reference: pd.DataFrame, current: pd.DataFrame, path: Path) -> dict[str, float]:
    """Save HTML and JSON reports, and return the drift distance for each column."""
    usable = [c for c in reference if reference[c].notna().any() and current[c].notna().any()]
    preset = DataDriftPreset(
        num_method="wasserstein",
        cat_method="jensenshannon",
        num_threshold=THRESHOLD,
        cat_threshold=THRESHOLD,
    )
    snapshot = Report([preset]).run(current[usable], reference[usable])
    snapshot.save_html(str(path.with_suffix(".html")))
    snapshot.save_json(str(path.with_suffix(".json")))
    return {
        m["config"]["column"]: float(m["value"])
        for m in snapshot.dict()["metrics"]
        if "column" in m["config"]
    }


def run(model: FraudModel, train, val, test, costs, out: Path, sample: int = 20_000) -> str:
    out.mkdir(parents=True, exist_ok=True)
    _, late = halve_by_time(val)
    watched = [c for c in WATCHED if c in model.preprocessor.columns_]
    columns = list(dict.fromkeys(top_features(model) + watched))

    def prepare(df: pd.DataFrame) -> pd.DataFrame:
        df = df.sample(min(sample, len(df)), random_state=42)
        return df.assign(**{SCORE: model.predict_proba(df[model.preprocessor.columns_])})

    # Scores are compared with late validation: training rows would look unrealistically confident
    train_ref, score_ref = prepare(train), prepare(late)
    test_sample = prepare(test)
    bad = perturb(test_sample)
    bad[SCORE] = model.predict_proba(bad[model.preprocessor.columns_])

    lines = [
        "# Drift summary",
        "",
        f"Features: {len(columns)} important or watched ones, against the training window.",
        "Scores: against late validation.",
        "",
        "| Window | Drifted features | Score drift | Mean score | Review or block |",
        "|---|---|---|---|---|",
    ]
    moved = {}
    for name, df in [("validation", score_ref), ("test", test_sample), ("perturbed", bad)]:
        distances = compare(train_ref[columns], df[columns], out / f"features_{name}")
        score = compare(score_ref[[SCORE]], df[[SCORE]], out / f"score_{name}")
        flagged = cost.three_way(
            df[SCORE], df["TransactionAmt"], costs.false_positive, costs.review
        )
        drifted = sorted(
            (c for c, d in distances.items() if d >= THRESHOLD), key=distances.get, reverse=True
        )
        moved[name] = drifted[:8]
        lines.append(
            f"| {name} | {len(drifted)} of {len(distances)} | {score[SCORE]:.3f} "
            f"| {df[SCORE].mean():.4f} | {(flagged != cost.APPROVE).mean():.1%} |"
        )
    lines += ["", "## Most shifted features", ""]
    lines += [f"- **{name}:** {', '.join(cols) or 'none'}" for name, cols in moved.items()]
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text)
    return text


def main() -> None:
    config = load_config()
    features = config.data.processed_dir.parent / "features"
    model = joblib.load("models/lightgbm-costed.joblib")  # only load files you created
    frames = [load(features / f"{name}.parquet") for name in ["train", "val", "test"]]
    print(run(model, *frames, config.costs, Path("reports")))


if __name__ == "__main__":
    main()
