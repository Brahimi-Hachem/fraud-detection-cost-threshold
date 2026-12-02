"""Ranking and threshold-free metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Average precision (area under the PR curve). Baseline equals the fraud rate."""
    return float(average_precision_score(y, p))


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p))


def recall_at_precision(y: np.ndarray, p: np.ndarray, min_precision: float) -> float:
    """Highest recall reachable while precision stays at or above min_precision.

    Returns 0.0 when no threshold reaches that precision.
    """
    precision, recall, _ = precision_recall_curve(y, p)
    ok = precision[:-1] >= min_precision  # last point has no threshold
    return float(recall[:-1][ok].max()) if ok.any() else 0.0
