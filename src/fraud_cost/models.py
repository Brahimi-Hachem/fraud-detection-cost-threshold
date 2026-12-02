"""Model families and imbalance strategies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FAMILIES = ("logreg", "lightgbm")
# none: plain fit. class_weight: loss weighted by inverse class frequency.
# undersample: keep all frauds, randomly drop legit rows to UNDERSAMPLE_RATIO x frauds (train only).
STRATEGIES = ("none", "class_weight", "undersample")
UNDERSAMPLE_RATIO = 10


def undersample(
    X: pd.DataFrame, y: pd.Series, ratio: int = UNDERSAMPLE_RATIO, seed: int = 42
) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y)
    fraud_idx = np.flatnonzero(y_arr == 1)
    legit_idx = np.flatnonzero(y_arr == 0)
    n_legit = min(len(legit_idx), ratio * len(fraud_idx))
    keep = np.concatenate([fraud_idx, rng.choice(legit_idx, n_legit, replace=False)])
    rng.shuffle(keep)
    return X.iloc[keep], y.iloc[keep]


def fit_model(
    family: str, strategy: str, X: pd.DataFrame, y: pd.Series, seed: int = 42
):  # -> fitted sklearn-style estimator with predict_proba
    if family not in FAMILIES or strategy not in STRATEGIES:
        raise ValueError(f"unknown family/strategy: {family}/{strategy}")
    if strategy == "undersample":
        X, y = undersample(X, y, seed=seed)
    cw = "balanced" if strategy == "class_weight" else None
    if family == "logreg":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight=cw, random_state=seed),
        )
    else:
        model = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            class_weight=cw,
            random_state=seed,
            verbose=-1,
        )
    return model.fit(X, y)
