"""Probability calibration fitted on the validation set."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss


def fit_isotonic(p_val: np.ndarray, y_val: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    return iso.fit(p_val, y_val)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(brier_score_loss(y, p))
