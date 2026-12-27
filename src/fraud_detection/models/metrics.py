import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve


def recall_at_fpr(y_true, scores, max_fpr: float = 0.01) -> float:
    """Share of fraud caught while flagging at most max_fpr of legitimate transactions."""
    fpr, tpr, _ = roc_curve(y_true, scores, drop_intermediate=False)
    return float(tpr[fpr <= max_fpr].max())


def best_f2(y_true, scores) -> tuple[float, float]:
    """Highest F2 over all thresholds, and that threshold. F2 weights recall above precision."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]  # the last point has no threshold
    bottom = 4 * precision + recall
    f2 = np.divide(5 * precision * recall, bottom, out=np.zeros_like(bottom), where=bottom > 0)
    i = int(np.argmax(f2))
    return float(f2[i]), float(thresholds[i])


def evaluate(y_true, scores) -> dict[str, float]:
    f2, threshold = best_f2(y_true, scores)
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "recall_at_1pct_fpr": recall_at_fpr(y_true, scores),
        "f2_best": f2,
        "f2_threshold": threshold,
    }
