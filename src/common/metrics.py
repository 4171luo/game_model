from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

RECALL_AT_TOP10 = "recall_at_top10（Top10%召回率）"
LIFT_AT_TOP10 = "lift_at_top10（Top10%提升倍数）"
AUC = "auc（ROC曲线下面积）"
PR_AUC = "pr_auc（PR曲线下面积）"


def recall_at_top_fraction(y_true, y_score, fraction: float = 0.1) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(y_true) == 0 or y_true.sum() == 0:
        return 0.0
    k = max(1, int(np.ceil(len(y_true) * fraction)))
    idx = np.argsort(-y_score)[:k]
    return float(y_true[idx].sum() / y_true.sum())


def lift_at_top_fraction(y_true, y_score, fraction: float = 0.1) -> float:
    y_true = np.asarray(y_true)
    base = float(y_true.mean()) if len(y_true) else 0.0
    if base == 0.0:
        return 0.0
    k = max(1, int(np.ceil(len(y_true) * fraction)))
    idx = np.argsort(-np.asarray(y_score))[:k]
    return float(y_true[idx].mean() / base)


def classification_metrics(y_true, y_score) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    metrics = {
        RECALL_AT_TOP10: recall_at_top_fraction(y_true, y_score, 0.1),
        LIFT_AT_TOP10: lift_at_top_fraction(y_true, y_score, 0.1),
    }
    try:
        metrics[AUC] = float(roc_auc_score(y_true, y_score))
    except ValueError:
        metrics[AUC] = 0.0
    try:
        metrics[PR_AUC] = float(average_precision_score(y_true, y_score))
    except ValueError:
        metrics[PR_AUC] = 0.0
    return metrics
