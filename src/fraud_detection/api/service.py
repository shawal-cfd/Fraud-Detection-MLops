"""Score one transaction the same way the training data was built."""

from collections import defaultdict
from threading import Lock

import numpy as np

from fraud_detection.api.schema import Prediction, Reason, Thresholds, Transaction
from fraud_detection.config import CostConfig
from fraud_detection.features.build import DAY, WINDOWS
from fraud_detection.models import cost
from fraud_detection.models.bundle import FraudModel

DERIVED = {
    "txn_count_1h": "Transactions on this card in the past hour",
    "txn_count_24h": "Transactions on this card in the past 24 hours",
    "past_txn_count": "Earlier transactions on this card",
    "amount_to_past_mean": "Amount compared with this card's average",
    "hour_sin": "Time of day",
    "hour_cos": "Time of day",
}
LABELS = DERIVED | {"TransactionAmt": "Transaction amount", "ProductCD": "Product type"}
DECISIONS = {cost.APPROVE: "approve", cost.REVIEW: "review", cost.BLOCK: "block"}


class HistoryStore:
    """Past (time, amount) pairs per guessed account. Lost on restart, one process only."""

    def __init__(self):
        self._rows = defaultdict(list)
        self._lock = Lock()

    def features(self, t: Transaction) -> dict[str, float]:
        """Same definitions as features.build.add_features, without the pandas overhead.

        tests/test_api.py checks that the two agree.
        """
        known = None not in (t.card1, t.addr1, t.D1)
        key = (t.card1, t.addr1, t.TransactionDT // DAY - t.D1) if known else None
        with self._lock:
            past = list(self._rows.get(key, []))
            if known:
                self._rows[key].append((t.TransactionDT, t.TransactionAmt))

        now = t.TransactionDT
        earlier = [(time, amount) for time, amount in past if time < now]
        out = {
            name: float(sum(time >= now - seconds for time, _ in earlier)) if known else np.nan
            for name, seconds in WINDOWS.items()
        }
        out["past_txn_count"] = float(len(earlier)) if known else np.nan
        out["amount_to_past_mean"] = (
            t.TransactionAmt / (sum(amount for _, amount in earlier) / len(earlier))
            if earlier
            else np.nan
        )
        angle = 2 * np.pi * (now % DAY) / DAY
        out["hour_sin"] = float(np.sin(angle))
        out["hour_cos"] = float(np.cos(angle))
        return out


def thresholds(amount: float, costs: CostConfig) -> Thresholds:
    """The probability cut-offs that cost.three_way implies for this amount."""
    review_above = costs.review / amount
    block_above = 1 - costs.review / costs.false_positive
    if review_above < block_above:
        return Thresholds(review_above=review_above, block_above=block_above)
    return Thresholds(
        review_above=None, block_above=costs.false_positive / (costs.false_positive + amount)
    )


class Scorer:
    def __init__(self, model: FraudModel, costs: CostConfig):
        self.model = model
        self.costs = costs
        self.history = HistoryStore()
        self.columns = model.preprocessor.columns_
        self.codes = {
            name: {category: i for i, category in enumerate(categories)}
            for name, categories in model.preprocessor.categories_.items()
        }

    def _raw_values(self, t: Transaction) -> dict:
        core = t.model_dump(exclude={"features", "TransactionDT"})
        clash = set(t.features) & (set(core) | set(DERIVED))
        unknown = set(t.features) - set(self.columns)
        if clash or unknown:
            raise ValueError(f"not allowed in features: {sorted(clash | unknown)}")
        values = core | t.features
        for name, value in values.items():
            expected = str if name in self.codes else float
            if value is not None and not isinstance(value, expected):
                raise ValueError(f"{name} must be a {'string' if expected is str else 'number'}")
        return values

    def _matrix(self, values: dict) -> np.ndarray:
        """One row as LightGBM sees it: numbers, plus each category's position in training.

        Building a DataFrame for every request is much slower. tests/test_api.py checks
        that both routes give the same probability.
        """
        x = np.full((1, len(self.columns)), np.nan, dtype=np.float32)
        for i, name in enumerate(self.columns):
            value = values.get(name)
            if value is None:
                continue
            if name in self.codes:
                x[0, i] = self.codes[name].get(value, np.nan)  # unseen means missing
            else:
                x[0, i] = value
        return x

    def score(self, t: Transaction) -> Prediction:
        values = self._raw_values(t)  # validate before touching history
        derived = self.history.features(t)
        values |= {name: derived[name] for name in DERIVED}

        x = self._matrix(values)

        booster = self.model.classifier.booster_
        best = self.model.classifier.best_iteration_
        raw = booster.predict(x, num_iteration=best, num_threads=1)
        p = float(self.model.calibrator.predict(raw)[0])
        # LightGBM computes TreeSHAP itself; the last column is the baseline.
        # One thread: for a single row, more threads were far slower on Windows.
        shap = booster.predict(x, num_iteration=best, pred_contrib=True, num_threads=1)[0][:-1]

        reasons = []
        for i in np.argsort(-np.abs(shap))[:3]:
            name = self.columns[i]
            value = values.get(name)
            if value is not None and not isinstance(value, str):
                value = None if np.isnan(value) else float(value)
            reasons.append(
                Reason(
                    feature=LABELS.get(name, f"{name} (anonymised)"),
                    value=value,
                    contribution=float(shap[i]),
                    effect="raises risk" if shap[i] > 0 else "lowers risk",
                )
            )

        decision = cost.three_way(
            [p], [t.TransactionAmt], self.costs.false_positive, self.costs.review
        )[0]
        return Prediction(
            fraud_probability=p,
            decision=DECISIONS[int(decision)],
            threshold_used=thresholds(t.TransactionAmt, self.costs),
            reasons=reasons,
        )
