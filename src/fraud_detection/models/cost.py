"""Turn calibrated probabilities into decisions and price them in dollars.

A missed fraud costs the transaction amount. Blocking a good transaction costs fp_cost.
A review costs review_cost and is assumed to reach the right answer.
"""

import numpy as np

APPROVE, REVIEW, BLOCK = 0, 1, 2


def block_above(p, threshold) -> np.ndarray:
    return np.where(np.asarray(p) > threshold, BLOCK, APPROVE)


def amount_aware(p, amount, fp_cost: float) -> np.ndarray:
    """Block when the expected loss of approving, p * amount, exceeds (1 - p) * fp_cost."""
    return block_above(p, fp_cost / (fp_cost + np.asarray(amount, dtype=float)))


def three_way(p, amount, fp_cost: float, review_cost: float) -> np.ndarray:
    """Pick the action with the lowest expected cost for each transaction."""
    p = np.asarray(p, dtype=float)
    expected = np.stack(
        [p * np.asarray(amount, dtype=float), np.full(len(p), review_cost), (1 - p) * fp_cost]
    )  # rows are in APPROVE, REVIEW, BLOCK order
    return expected.argmin(axis=0)


def total_cost(y, amount, decisions, fp_cost: float, review_cost: float = 0.0) -> float:
    y, amount = np.asarray(y), np.asarray(amount, dtype=float)
    missed = amount[(decisions == APPROVE) & (y == 1)].sum()
    wrongly_blocked = ((decisions == BLOCK) & (y == 0)).sum() * fp_cost
    reviews = (decisions == REVIEW).sum() * review_cost
    return float(missed + wrongly_blocked + reviews)


def best_threshold(y, p, amount, fp_cost: float) -> float:
    """The single cut-off with the lowest total cost. Tune it on data you will not report on."""
    candidates = np.unique(np.concatenate([np.linspace(0, 1, 501), [1.0]]))
    costs = [total_cost(y, amount, block_above(p, t), fp_cost) for t in candidates]
    return float(candidates[int(np.argmin(costs))])
