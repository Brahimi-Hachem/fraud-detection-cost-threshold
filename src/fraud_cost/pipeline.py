"""End-to-end run: time split, 6 models, selection on validation, calibration,
threshold from the amount-based cost model on validation, one evaluation on test.

Cost model: a missed fraud costs its Amount; a false alarm costs
review_eur + p_churn * client_value_eur (config/costs.toml).

Run: python -m fraud_cost.pipeline --data data/raw/creditcard.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from fraud_cost.calibration import brier, fit_isotonic  # noqa: E402
from fraud_cost.costs import (  # noqa: E402
    DEFAULT_GRID,
    best_threshold,
    confusion,
    cost_curve,
    expected_cost,
    load_cost_config,
)
from fraud_cost.data import FEATURES, TARGET, load_transactions, time_split  # noqa: E402
from fraud_cost.explain import feature_importance  # noqa: E402
from fraud_cost.metrics import pr_auc, recall_at_precision, roc_auc  # noqa: E402
from fraud_cost.models import FAMILIES, STRATEGIES, fit_model  # noqa: E402

PRECISION_TARGET = 0.80
DEFAULT_THRESHOLD = 0.5
SENSITIVITY_FP_EUR = list(np.linspace(2.0, 50.0, 25).round(2))


def bootstrap_ci(y, p, amount, thr, thr_old, fp_cost, n_boot: int, seed: int) -> dict:
    """95% bootstrap intervals on the test set: PR-AUC and the cost saving vs 0.5."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    amount = np.asarray(amount)
    n = len(y)
    aucs, savings, savings_eur, savings_old = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb, ab = y[idx], p[idx], amount[idx]
        if yb.sum() == 0:
            continue
        aucs.append(pr_auc(yb, pb))
        s = expected_cost(yb, pb, DEFAULT_THRESHOLD, ab, fp_cost) - expected_cost(
            yb, pb, thr, ab, fp_cost
        )
        savings.append(s)
        savings_eur.append(s * n)
        savings_old.append(
            expected_cost(yb, pb, thr_old, ab, fp_cost) - expected_cost(yb, pb, thr, ab, fp_cost)
        )

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    return {
        "n_boot": len(aucs),
        "pr_auc_95ci": ci(aucs),
        "saving_per_txn_95ci": ci(savings),
        "saving_total_eur_95ci": ci(savings_eur),
        "share_of_resamples_saving_positive": float(np.mean(np.array(savings) > 0)),
        "saving_vs_earlier_fixed_threshold_per_txn_95ci": ci(savings_old),
    }


def _plot_pr(y, probs: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, p in probs.items():
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, label=f"{name} (AP={pr_auc(y, p):.3f})")
    ax.axhline(float(np.mean(y)), color="grey", ls=":", label="no-skill (fraud rate)")
    ax.set(xlabel="Recall", ylabel="Precision", title="Test set: precision-recall curves")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_cost(y, p, amount, fp_cost, thr_new, thr_old, path: Path) -> None:
    costs = cost_curve(y, p, amount, fp_cost, DEFAULT_GRID)
    c_new = expected_cost(y, p, thr_new, amount, fp_cost)
    c_def = expected_cost(y, p, DEFAULT_THRESHOLD, amount, fp_cost)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(DEFAULT_GRID, costs, label="expected cost per transaction (test)")
    ax.axvline(DEFAULT_THRESHOLD, color="tab:red", ls="--", label=f"default 0.5 ({c_def:.3f})")
    ax.axvline(
        thr_new,
        color="tab:green",
        ls="--",
        label=f"amount-based, chosen on validation {thr_new:.3f} ({c_new:.3f})",
    )
    ax.axvline(
        thr_old, color="tab:purple", ls=":", label=f"earlier fixed-cost threshold {thr_old:.3f}"
    )
    top = 1.5 * max(c_def, c_new)
    ax.set_ylim(0, top)
    ax.set(
        xlabel="Decision threshold",
        ylabel="Expected cost per transaction, EUR (y zoomed)",
        title=f"Test cost curve (FA cost {fp_cost:g} EUR, FN = amount), calibrated model",
    )
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_calibration(y, raw, cal, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, p in [("raw", raw), ("isotonic on validation", cal)]:
        frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=name)
    ax.plot([0, 1], [0, 1], color="grey", ls=":")
    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed fraud fraction",
        title="Reliability (test set)",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_importance(imp: pd.DataFrame, path: Path) -> None:
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(top["feature"], top["importance"])
    ax.set(xlabel=imp.attrs["method"], title="Top 15 features (selected model)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_sensitivity(sens: pd.DataFrame, path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(
        sens["fp_cost_eur"],
        sens["threshold"],
        color="tab:green",
        marker="o",
        ms=3,
        label="chosen threshold (validation)",
    )
    ax1.axhline(DEFAULT_THRESHOLD, color="tab:red", ls="--", label="default 0.5")
    ax1.set(xlabel="False-alarm cost, EUR (review + churn term)", ylabel="threshold")
    ax2 = ax1.twinx()
    ax2.plot(
        sens["fp_cost_eur"],
        sens["saving_total_eur"],
        color="tab:blue",
        marker="s",
        ms=3,
        label="test saving vs 0.5, EUR (total)",
    )
    ax2.axhline(0, color="grey", ls=":")
    ax2.set_ylabel("saving vs 0.5, EUR on test window")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    ax1.set_title("Sensitivity to the false-alarm cost (FN = amount)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(
    data_path, costs_path, results_path, figures_dir, n_boot: int = 500, seed: int = 42
) -> dict:
    df = load_transactions(data_path)
    split = time_split(df)
    cfg = load_cost_config(costs_path)
    fp_cost = cfg.false_alarm.total
    Xtr, ytr = split.train[FEATURES], split.train[TARGET]
    Xva, yva = split.val[FEATURES], split.val[TARGET].to_numpy()
    Xte, yte = split.test[FEATURES], split.test[TARGET].to_numpy()
    av = split.val["Amount"].to_numpy(dtype=float)
    at = split.test["Amount"].to_numpy(dtype=float)

    # 1. Fit all family x strategy combinations; keep raw probabilities.
    fitted, val_rows = {}, []
    for fam in FAMILIES:
        for strat in STRATEGIES:
            m = fit_model(fam, strat, Xtr, ytr, seed=seed)
            pv = m.predict_proba(Xva)[:, 1]
            fitted[(fam, strat)] = m
            val_rows.append(
                {
                    "family": fam,
                    "strategy": strat,
                    "val_pr_auc": pr_auc(yva, pv),
                    "val_roc_auc": roc_auc(yva, pv),
                }
            )
    val_table = pd.DataFrame(val_rows).sort_values("val_pr_auc", ascending=False)

    # 2. Selection on validation only (PR-AUC).
    best_fam, best_strat = val_table.iloc[0][["family", "strategy"]]
    model = fitted[(best_fam, best_strat)]
    pv_raw = model.predict_proba(Xva)[:, 1]
    pt_raw = model.predict_proba(Xte)[:, 1]

    # 3. Calibrate on validation; thresholds chosen on validation, calibrated probabilities.
    iso = fit_isotonic(pv_raw, yva)
    pv = iso.predict(pv_raw)
    pt = iso.predict(pt_raw)
    thr_cal, cost_val_cal = best_threshold(yva, pv, av, fp_cost)
    thr_old, cost_val_old = best_threshold(yva, pv, cfg.reference_fn, cfg.reference_fp)

    # 4. Single test evaluation under the amount-based cost model.
    rules = {
        "default_0.5": DEFAULT_THRESHOLD,
        "amount_based_cost_threshold": thr_cal,
        "earlier_fixed_cost_threshold": thr_old,
    }
    decisions = {}
    for name, thr in rules.items():
        c = expected_cost(yte, pt, thr, at, fp_cost)
        decisions[name] = {
            "threshold": thr,
            "expected_cost_per_txn_eur": c,
            "expected_cost_total_eur": c * len(yte),
            **confusion(yte, pt, thr),
        }
    c_def = decisions["default_0.5"]["expected_cost_per_txn_eur"]
    c_new = decisions["amount_based_cost_threshold"]["expected_cost_per_txn_eur"]
    c_old = decisions["earlier_fixed_cost_threshold"]["expected_cost_per_txn_eur"]
    thr_oracle, _ = best_threshold(yte, pt, at, fp_cost)  # reference only, never used to decide

    test_rows, all_test_probs = [], {}
    for fam, strat in fitted:
        p = fitted[(fam, strat)].predict_proba(split.test[FEATURES])[:, 1]
        all_test_probs[f"{fam}/{strat}"] = p
        test_rows.append(
            {
                "family": fam,
                "strategy": strat,
                "test_pr_auc": pr_auc(yte, p),
                "test_roc_auc": roc_auc(yte, p),
                "test_recall_at_precision_0.80": recall_at_precision(yte, p, PRECISION_TARGET),
            }
        )
    test_table = pd.DataFrame(test_rows)

    boot = bootstrap_ci(yte, pt, at, thr_cal, thr_old, fp_cost, n_boot=n_boot, seed=seed)
    imp = feature_importance(model, split.train, FEATURES, seed=seed)

    # 5. Sensitivity to the false-alarm cost (FN stays the amount).
    sens_rows = []
    for fpe in SENSITIVITY_FP_EUR:
        thr_f, _ = best_threshold(yva, pv, av, float(fpe))
        s_per = expected_cost(yte, pt, DEFAULT_THRESHOLD, at, float(fpe)) - expected_cost(
            yte, pt, thr_f, at, float(fpe)
        )
        sens_rows.append(
            {
                "fp_cost_eur": float(fpe),
                "threshold": thr_f,
                "saving_per_txn_eur": s_per,
                "saving_total_eur": s_per * len(yte),
            }
        )
    sens = pd.DataFrame(sens_rows)

    results = {
        "data": {
            "rows": len(df),
            "fraud_rate_all": float(df[TARGET].mean()),
            "splits": {
                name: {
                    "rows": len(s),
                    "frauds": int(s[TARGET].sum()),
                    "time_min": float(s["Time"].min()),
                    "time_max": float(s["Time"].max()),
                }
                for name, s in [("train", split.train), ("val", split.val), ("test", split.test)]
            },
            "split_method": "chronological 60/20/20 by Time, no shuffling",
            "amount_currency_assumption": "EUR (dataset does not state currency)",
        },
        "costs": {
            "fn_cost": "transaction Amount (missed fraud)",
            "fp_review_eur": cfg.false_alarm.review_eur,
            "fp_p_churn": cfg.false_alarm.p_churn,
            "fp_client_value_eur": cfg.false_alarm.client_value_eur,
            "fp_cost_eur_total": fp_cost,
            "reference_fixed_fn": cfg.reference_fn,
            "reference_fixed_fp": cfg.reference_fp,
        },
        "validation_model_table": val_table.round(6).to_dict(orient="records"),
        "test_model_table": test_table.round(6).to_dict(orient="records"),
        "selected_model": {
            "family": best_fam,
            "strategy": best_strat,
            "calibration": "isotonic fitted on validation",
        },
        "thresholds": {
            "amount_based_chosen_on_validation": thr_cal,
            "validation_expected_cost_eur_per_txn": cost_val_cal,
            "earlier_fixed_cost_chosen_on_validation": thr_old,
            "earlier_fixed_cost_validation_cost_eur_per_txn": cost_val_old,
            "test_oracle_threshold_reference_only": thr_oracle,
        },
        "test_decisions": decisions,
        "saving_amount_based_vs_default_0.5": {
            "per_txn_eur": c_def - c_new,
            "total_eur": (c_def - c_new) * len(yte),
            "relative_pct": 100 * (c_def - c_new) / c_def if c_def else 0.0,
        },
        "saving_amount_based_vs_earlier_fixed_threshold": {
            "per_txn_eur": c_old - c_new,
            "total_eur": (c_old - c_new) * len(yte),
        },
        "calibration_brier_test": {"raw": brier(yte, pt_raw), "calibrated": brier(yte, pt)},
        "bootstrap_test_amount_based_threshold": boot,
        "sensitivity_false_alarm_cost": sens.round(6).to_dict(orient="records"),
        "feature_importance_top10": {
            "method": imp.attrs["method"],
            "top10": imp.head(10).round(6).to_dict(orient="records"),
        },
        "settings": {
            "seed": seed,
            "precision_target": PRECISION_TARGET,
            "default_threshold": DEFAULT_THRESHOLD,
            "undersample_ratio": 10,
            "features": FEATURES,
        },
    }

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    _plot_pr(yte, all_test_probs, figures_dir / "pr_curves_test.png")
    _plot_cost(yte, pt, at, fp_cost, thr_cal, thr_old, figures_dir / "cost_curve_test.png")
    _plot_calibration(yte, pt_raw, pt, figures_dir / "calibration_test.png")
    _plot_importance(imp, figures_dir / "feature_importance.png")
    _plot_sensitivity(sens, figures_dir / "sensitivity_false_alarm_cost.png")

    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    here = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=here / "data" / "raw" / "creditcard.csv")
    ap.add_argument("--costs", default=here / "config" / "costs.toml")
    ap.add_argument("--results", default=here / "results" / "results.json")
    ap.add_argument("--figures", default=here / "figures")
    ap.add_argument("--n-boot", type=int, default=500)
    args = ap.parse_args()
    res = run(args.data, args.costs, args.results, args.figures, n_boot=args.n_boot)
    print(
        json.dumps(
            {
                "selected": res["selected_model"],
                "thresholds": res["thresholds"],
                "saving": res["saving_amount_based_vs_default_0.5"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
