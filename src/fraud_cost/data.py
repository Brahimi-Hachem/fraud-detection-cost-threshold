"""Load the credit-card transactions CSV and split it by time."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "Class"
TIME_COL = "Time"
AMOUNT_COL = "Amount"
PCA_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = [*PCA_COLS, "log_amount"]


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Read the CSV, check the columns, sort by time and add log(1 + amount)."""
    df = pd.read_csv(path)
    missing = {TARGET, TIME_COL, AMOUNT_COL, *PCA_COLS} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    df = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)
    df["log_amount"] = np.log1p(df[AMOUNT_COL])
    return df


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def time_split(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2) -> Split:
    """Chronological split: the oldest transactions train, the newest test.

    No shuffling, so no future information reaches the training set.
    """
    if not (0 < train_frac and 0 < val_frac and train_frac + val_frac < 1):
        raise ValueError("fractions must be positive and sum to less than 1")
    n = len(df)
    i1 = int(n * train_frac)
    i2 = int(n * (train_frac + val_frac))
    return Split(df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:])
