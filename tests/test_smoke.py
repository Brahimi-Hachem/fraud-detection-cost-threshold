"""Smoke test: the whole pipeline runs on a small synthetic file and writes its outputs."""

import json

import numpy as np
import pandas as pd

from fraud_cost.pipeline import run


def test_pipeline_runs_end_to_end(tmp_path):
    rng = np.random.default_rng(7)
    n = 6000
    y = (rng.random(n) < 0.03).astype(int)
    cols = {f"V{i}": rng.normal(size=n) + 0.5 * y * (i % 3 == 0) for i in range(1, 29)}
    cols["Time"] = np.arange(n, dtype=float)
    cols["Amount"] = rng.gamma(2.0, 30.0, n)
    cols["Class"] = y
    data = tmp_path / "small.csv"
    pd.DataFrame(cols).to_csv(data, index=False)
    costs = tmp_path / "costs.toml"
    costs.write_text(
        "[false_alarm]\n"
        "review_eur = 10.0\n"
        "p_churn = 0.02\n"
        "client_value_eur = 500.0\n"
        "[reference_fixed]\n"
        "cost_fn = 100.0\n"
        "cost_fp = 5.0\n",
        encoding="utf-8",
    )

    res = run(data, costs, tmp_path / "out" / "results.json", tmp_path / "figs", n_boot=20)

    thr = res["thresholds"]["amount_based_chosen_on_validation"]
    assert 0.0 <= thr <= 1.0
    saved = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert saved["selected_model"]["family"] in ("logreg", "lightgbm")
    assert len(list((tmp_path / "figs").glob("*.png"))) == 5
