"""Business cost model and cost-based threshold selection.

Missed fraud (FN) costs the transaction's Amount. A false alarm (FP) costs
review_eur + p_churn * client_value_eur (a fixed amount per alert).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_GRID = np.linspace(0.0, 1.0, 1001)


@dataclass(frozen=True)
class FalseAlarmCost:
    review_eur: float
    p_churn: float
    client_value_eur: float

    def __post_init__(self) -> None:
        if self.review_eur < 0 or self.client_value_eur < 0:
            raise ValueError("costs must be non-negative")
        if not 0 <= self.p_churn <= 1:
            raise ValueError("p_churn must be in [0, 1]")

    @property
    def total(self) -> float:
        return self.review_eur + self.p_churn * self.client_value_eur


@dataclass(frozen=True)
class CostConfig:
    false_alarm: FalseAlarmCost
    reference_fn: float  # fixed FN cost of the earlier reference model
    reference_fp: float  # fixed FP cost of the earlier reference model


def load_cost_config(path: str | Path) -> CostConfig:
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    fa = cfg["false_alarm"]
    ref = cfg["reference_fixed"]
    return CostConfig(
        false_alarm=FalseAlarmCost(
            review_eur=float(fa["review_eur"]),
            p_churn=float(fa["p_churn"]),
            client_value_eur=float(fa["client_value_eur"]),
        ),
        reference_fn=float(ref["cost_fn"]),
        reference_fp=float(ref["cost_fp"]),
    )


def decide(p: np.ndarray, threshold: float) -> np.ndarray:
    """Flag a transaction as fraud when its probability reaches the threshold."""
    return (np.asarray(p) >= threshold).astype(int)


def confusion(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, int]:
    y = np.asarray(y)
    pred = decide(p, threshold)
    return {
        "tp": int(np.sum((y == 1) & (pred == 1))),
        "fp": int(np.sum((y == 0) & (pred == 1))),
        "fn": int(np.sum((y == 1) & (pred == 0))),
        "tn": int(np.sum((y == 0) & (pred == 0))),
    }


def expected_cost(
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
    fn_cost: np.ndarray | float,
    fp_cost: float,
) -> float:
    """Average cost per transaction at a threshold.

    fn_cost: scalar, or one value per transaction (e.g. the Amount column).
    """
    y = np.asarray(y)
    pred = decide(p, threshold)
    fn_vec = np.broadcast_to(np.asarray(fn_cost, dtype=float), y.shape)
    missed = (y == 1) & (pred == 0)
    false_alarm = (y == 0) & (pred == 1)
    total = fn_vec[missed].sum() + fp_cost * false_alarm.sum()
    return float(total / len(y))


def cost_curve(
    y: np.ndarray,
    p: np.ndarray,
    fn_cost: np.ndarray | float,
    fp_cost: float,
    grid: np.ndarray = DEFAULT_GRID,
) -> np.ndarray:
    return np.array([expected_cost(y, p, t, fn_cost, fp_cost) for t in grid])


def best_threshold(
    y: np.ndarray,
    p: np.ndarray,
    fn_cost: np.ndarray | float,
    fp_cost: float,
    grid: np.ndarray = DEFAULT_GRID,
) -> tuple[float, float]:
    """Threshold with the lowest expected cost. Ties go to the lowest threshold."""
    costs = cost_curve(y, p, fn_cost, fp_cost, grid)
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])
