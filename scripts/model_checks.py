"""Sanity checks for the LightGBM model. Run from the project root. Does not read the test split."""

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score

from fraud_detection.config import load_config
from fraud_detection.features.preprocess import split_xy
from fraud_detection.models import cost
from fraud_detection.models.bundle import CategoryEncoder
from fraud_detection.models.costed import halve_by_time
from fraud_detection.models.train import load

config = load_config()
folder = config.data.processed_dir.parent / "features"
train, val = load(folder / "train.parquet"), load(folder / "val.parquet")
_, late = halve_by_time(val)
model = joblib.load("models/lightgbm-costed.joblib")  # only load files you created

x, y = split_xy(late)
x_train, y_train = split_xy(train)
raw = model.raw_scores(x)
p = model.predict_proba(x)


def check(name: str, ok: bool, detail: str) -> None:
    print(f"[{'PASS' if ok else 'LOOK'}] {name}: {detail}")


rate = y.mean()
pr_auc = average_precision_score(y, raw)
check("Beats random", pr_auc > 5 * rate, f"PR-AUC {pr_auc:.3f}, fraud rate {rate:.3f}")

train_auc = average_precision_score(y_train, model.raw_scores(x_train))
check("Overfitting", train_auc - pr_auc < 0.25, f"train {train_auc:.3f} vs validation {pr_auc:.3f}")

check("Average calibration", abs(p.mean() - rate) < 0.25 * rate,
      f"predicted {p.mean():.4f}, actual {rate:.4f}")

print("\nCalibration by score range (predicted should be close to actual)")
for low, high in [(0, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)]:
    rows = (p >= low) & (p < high)
    if rows.any():
        print(f"  {low:.2f}-{min(high, 1):.2f}: rows={rows.sum():>6,} "
              f"predicted={p[rows].mean():.3f} actual={y.to_numpy()[rows].mean():.3f}")
print()

gain = model.classifier.booster_.feature_importance(importance_type="gain")
top = int(np.argmax(gain))
share = gain[top] / gain.sum()
check("No single feature dominates", share < 0.4,
      f"{model.preprocessor.columns_[top]} has {share:.1%} of total gain")

week = late["TransactionDT"] // (7 * 86_400)
weekly = [average_precision_score(y[week == w], raw[week == w])
          for w in sorted(week.unique()) if y[week == w].sum() >= 30]
if weekly:
    check("Stable week to week", min(weekly) > 0.7 * pr_auc,
          "PR-AUC by week " + ", ".join(f"{v:.3f}" for v in weekly))

amount = late["TransactionAmt"].to_numpy(dtype=float)
fp = config.costs.false_positive
spent = cost.total_cost(y, amount, cost.amount_aware(p, amount, fp), fp)
nothing = cost.total_cost(y, amount, cost.block_above(p, 1.0), fp)
check("Saves money", spent < nothing, f"${spent:,.0f} vs ${nothing:,.0f} with no system")

# If labels are random, the model must not be able to predict real fraud
print("\nTraining on shuffled labels...")
sample = train.sample(min(100_000, len(train)), random_state=0)
xs, ys = split_xy(sample)
encoder = CategoryEncoder().fit(xs)
shuffled = np.random.default_rng(0).permutation(ys.to_numpy())
dummy = lgb.LGBMClassifier(n_estimators=50, num_leaves=31, min_child_samples=100, verbose=-1)
dummy.fit(encoder.transform(xs), shuffled)
dummy_auc = average_precision_score(y, dummy.predict_proba(encoder.transform(x))[:, 1])
check("Shuffled labels learn nothing", dummy_auc < 2 * rate,
      f"PR-AUC {dummy_auc:.3f}, should be near {rate:.3f}")
