import numpy as np
import pytest

from fraud_cost.costs import FalseAlarmCost, best_threshold, expected_cost
from fraud_cost.metrics import pr_auc, recall_at_precision


def test_expected_cost_hand_computed_fixed_costs():
    y = np.array([1, 0, 0, 1])
    p = np.array([0.9, 0.7, 0.2, 0.3])
    # threshold 0.5: TP idx0, FP idx1, TN idx2, FN idx3 -> (100 + 5) / 4
    assert expected_cost(y, p, 0.5, 100.0, 5.0) == pytest.approx(105 / 4)


def test_expected_cost_uses_amount_per_missed_fraud():
    y = np.array([1, 0, 0, 1])
    p = np.array([0.9, 0.7, 0.2, 0.3])
    amount = np.array([50.0, 10.0, 10.0, 300.0])
    # FN is idx3 (amount 300); FP is idx1 (fixed 20 EUR) -> (300 + 20) / 4
    assert expected_cost(y, p, 0.5, amount, 20.0) == pytest.approx(320 / 4)


def test_false_alarm_total_is_review_plus_churn():
    fa = FalseAlarmCost(review_eur=10.0, p_churn=0.02, client_value_eur=500.0)
    assert fa.total == pytest.approx(20.0)
    with pytest.raises(ValueError):
        FalseAlarmCost(review_eur=1.0, p_churn=1.5, client_value_eur=1.0)


def test_higher_fn_cost_lowers_threshold():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(0.3 * y + rng.normal(0.35, 0.2, 2000), 0, 1)
    thr_cheap_fn, _ = best_threshold(y, p, 1.0, 1000.0)
    thr_costly_fn, _ = best_threshold(y, p, 1000.0, 1.0)
    # Missing fraud costs far more: flag more, so the threshold must be lower.
    assert thr_costly_fn < thr_cheap_fn


def test_best_threshold_is_no_worse_than_default():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 1000)
    p = np.clip(0.4 * y + rng.normal(0.3, 0.25, 1000), 0, 1)
    amount = rng.gamma(2.0, 30.0, 1000)
    _, best = best_threshold(y, p, amount, 20.0)
    assert best <= expected_cost(y, p, 0.5, amount, 20.0) + 1e-12


def test_pr_auc_and_recall_at_precision_on_perfect_ranking():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert pr_auc(y, p) == pytest.approx(1.0)
    assert recall_at_precision(y, p, 0.99) == pytest.approx(1.0)


def test_recall_at_precision_zero_when_unreachable():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.4, 0.9, 0.3, 0.8])  # the top-ranked item is a negative
    assert recall_at_precision(y, p, 0.9) == 0.0
