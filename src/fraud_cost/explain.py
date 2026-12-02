"""Feature importance: SHAP values (LightGBM) or standardised coefficients (logistic regression)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def feature_importance(
    model, X: pd.DataFrame, features: list[str], max_rows: int = 5000, seed: int = 42
) -> pd.DataFrame:
    if hasattr(model, "booster_"):
        sample = X[features].sample(min(len(X), max_rows), random_state=seed)
        # LightGBM returns per-row SHAP contributions; the last column is the bias term.
        contrib = model.booster_.predict(sample, pred_contrib=True)
        score = np.abs(contrib[:, :-1]).mean(axis=0)
        method = "mean_abs_shap"
    else:
        coef = model.named_steps["logisticregression"].coef_[0]
        score = np.abs(coef)
        method = "abs_std_coef"
    out = pd.DataFrame({"feature": features, "importance": score})
    out = out.sort_values("importance", ascending=False).reset_index(drop=True)
    out.attrs["method"] = method
    return out
