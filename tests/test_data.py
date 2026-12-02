import numpy as np
import pandas as pd
import pytest

from fraud_cost.data import FEATURES, TARGET, load_transactions, time_split
from fraud_cost.models import undersample


def _synthetic_csv(path, n=500, seed=0):
    rng = np.random.default_rng(seed)
    cols = {f"V{i}": rng.normal(size=n) for i in range(1, 29)}
    cols["Time"] = np.sort(rng.uniform(0, 172800, n))[::-1]  # deliberately unsorted
    cols["Amount"] = rng.gamma(2.0, 30.0, n)
    cols[TARGET] = (rng.random(n) < 0.02).astype(int)
    pd.DataFrame(cols).to_csv(path, index=False)
    return path


def test_load_sorts_by_time_and_adds_log_amount(tmp_path):
    df = load_transactions(_synthetic_csv(tmp_path / "t.csv"))
    assert df["Time"].is_monotonic_increasing
    assert np.allclose(df["log_amount"], np.log1p(df["Amount"]))
    assert set(FEATURES) <= set(df.columns)


def test_time_split_is_chronological_and_complete(tmp_path):
    df = load_transactions(_synthetic_csv(tmp_path / "t.csv"))
    s = time_split(df)
    assert len(s.train) + len(s.val) + len(s.test) == len(df)
    assert s.train["Time"].max() <= s.val["Time"].min()
    assert s.val["Time"].max() <= s.test["Time"].min()


def test_time_split_rejects_bad_fractions(tmp_path):
    df = load_transactions(_synthetic_csv(tmp_path / "t.csv"))
    with pytest.raises(ValueError):
        time_split(df, train_frac=0.8, val_frac=0.3)


def test_undersample_keeps_all_frauds_and_sets_ratio():
    X = pd.DataFrame({"a": np.arange(1000)})
    y = pd.Series([1] * 20 + [0] * 980)
    Xu, yu = undersample(X, y, ratio=10, seed=0)
    assert yu.sum() == 20
    assert (yu == 0).sum() == 200
