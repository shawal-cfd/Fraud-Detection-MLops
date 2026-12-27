"""The one look at the test split. Writes docs/test_results.md and updates the README."""

import argparse
from pathlib import Path

import joblib

from fraud_detection.config import load_config
from fraud_detection.models.costed import halve_by_time, report
from fraud_detection.models.train import load

ROWS = {
    "PR-AUC": "pr_auc",
    "Recall at 1% FPR": "recall_at_1pct_fpr",
    "Cost per 10k, no fraud system": "cost_per_10k_approve_all",
    "Cost per 10k, threshold 0.5": "cost_per_10k_threshold_0.5",
    "Cost per 10k, single tuned threshold": "cost_per_10k_single_threshold",
    "Cost per 10k, amount-aware": "cost_per_10k_amount_aware",
    "Cost per 10k, with review": "cost_per_10k_with_review",
    "Share sent to review": "review_share",
}
START, END = "<!-- results:start -->", "<!-- results:end -->"


def render(logreg: dict, lightgbm: dict) -> str:
    def cell(key: str, value: float) -> str:
        if key.startswith("cost"):
            return f"${value:,.0f}"
        return f"{value:.1%}" if key == "review_share" else f"{value:.3f}"

    lines = ["| Test set | Logistic Regression | LightGBM |", "|---|---|---|"]
    lines += [
        f"| {label} | {cell(key, logreg[key])} | {cell(key, lightgbm[key])} |"
        for label, key in ROWS.items()
    ]
    key = "cost_per_10k_amount_aware"
    saved = logreg[key] - lightgbm[key]
    word = "saves" if saved >= 0 else "loses"
    lines += [
        "",
        f"**On the test set, LightGBM {word} ${abs(saved):,.0f} per 10,000 transactions "
        "compared with the Logistic Regression baseline (amount-aware policy).**",
        "",
        "The review row assumes analysts are always right.",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="look at the test set again")
    args = parser.parse_args()
    target = Path("docs/test_results.md")
    if target.exists() and not args.force:
        raise SystemExit(f"{target} exists. The test set is meant to be used once.")

    config = load_config()
    features = config.data.processed_dir.parent / "features"
    val, test = load(features / "val.parquet"), load(features / "test.parquet")
    early, _ = halve_by_time(val)
    results = {
        name: report(joblib.load(f"models/{name}-costed.joblib"), early, test, config.costs)
        for name in ["logreg", "lightgbm"]
    }
    text = render(results["logreg"], results["lightgbm"])
    target.write_text(f"# Test results\n\n{text}\n")

    readme = Path("README.md")
    content = readme.read_text(encoding="utf-8")
    if START in content and END in content:
        before, rest = content.split(START)
        after = rest.split(END)[1]
        readme.write_text(f"{before}{START}\n{text}\n{END}{after}", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
