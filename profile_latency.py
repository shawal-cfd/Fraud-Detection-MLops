"""Time each step of one prediction. Run from the project root."""

import json
import time
from pathlib import Path

import joblib
import numpy as np

from fraud_detection.api.schema import Transaction
from fraud_detection.api.service import DERIVED, Scorer
from fraud_detection.config import load_config

model = joblib.load("models/lightgbm-costed.joblib")
scorer = Scorer(model, load_config().costs)
t = Transaction(**json.loads(Path("data/example_request.json").read_text()))
booster = model.classifier.booster_
trees = model.classifier.best_iteration_


def median_ms(step) -> float:
    times = []
    for _ in range(50):
        start = time.perf_counter()
        step()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


values = scorer._raw_values(t)
history = scorer.history.features(t)
values |= {name: history[name] for name in DERIVED}
x = scorer._matrix(values)
raw = booster.predict(x, num_iteration=trees)

print(f"trees={trees} features={x.shape[1]}")
steps = {
    "history features": lambda: scorer.history.features(t),
    "build input row": lambda: scorer._matrix(values),
    "calibrate": lambda: model.calibrator.predict(raw),
}
for threads in [0, 1]:  # 0 is LightGBM's default
    steps[f"predict, threads={threads}"] = lambda n=threads: booster.predict(
        x, num_iteration=trees, num_threads=n
    )
    steps[f"SHAP, threads={threads}"] = lambda n=threads: booster.predict(
        x, num_iteration=trees, num_threads=n, pred_contrib=True
    )
for name, step in steps.items():
    print(f"{name:24} {median_ms(step):8.1f} ms")
