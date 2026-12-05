# fraud-detection-cost-threshold

[![CI](https://github.com/Brahimi-Hachem/fraud-detection-cost-threshold/actions/workflows/ci.yml/badge.svg)](https://github.com/Brahimi-Hachem/fraud-detection-cost-threshold/actions)

Imbalanced fraud classifier whose decision threshold comes from a business cost matrix, not from 0.5.
Re-implemented on public data (ULB credit-card transactions). Not based on, and unrelated to, any employer data.

## Problem
Only 0.17% of card transactions are fraud. Accuracy is meaningless here (always answering "legit" scores 99.83%).
The real question: at what score should a transaction be flagged, when a missed fraud and a false alarm cost different amounts?
The threshold is chosen on validation from that cost model, then tested once on later transactions.

## Data
- Source: Credit Card Fraud Detection dataset, Dal Pozzolo, Caelen, Johnson, Bontempi (2015); transactions by European cardholders, September 2013.
- Dataset link: https://www.openml.org/d/1597 (OpenML id 1597, "creditcard"); also on Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Licence: Open Data Commons Database Contents License (DbCL) 1.0, per the licence field cited in the Amazon fraud-dataset-benchmark README. OpenML lists the licence only as "Public". The Kaggle licence field was not confirmed on the page, so treat the licence as secondary-sourced until checked. Data is not redistributed in this repo; the download script fetches it.
- Size: 284,807 rows, 492 frauds, 30 features (V1-V28 are PCA components published by the authors, plus Time and Amount). Time span: 172,792 seconds (about 2 days).
- Currency: the dataset does not state it. Amounts are treated as EUR, as the cost assumptions assume.
- Raw data: not committed (`data/raw/` is git-ignored). Fetch with `data/download_data.py`. SHA-256 of the produced CSV is checked: `990eca3c0935d0dcc0161daf301a71ffad18b16d63f4bd336e0518d638f9e587`.

## Approach
1. **Split:** chronological 60/20/20 by `Time`, no shuffling (train 170,884 rows / 360 frauds; validation 56,961 / 57; test 56,962 / 75).
2. **Models:** logistic regression (standardised) and LightGBM (300 trees, fixed settings, not tuned).
3. **Imbalance handling, compared on the same splits:** none, class weights (`balanced`), random undersampling of legit rows to 10x the frauds (train only).
4. **Selection:** best validation PR-AUC. Test is not used for any choice.
5. **Calibration:** isotonic regression fitted on validation probabilities (Brier score before and after).
6. **Cost model (CEO assumptions, `config/costs.toml`):**
   - Missed fraud (FN) costs the transaction's **Amount**.
   - False alarm (FP) costs **review_eur + p_churn x client_value_eur** = 10 + 0.02 x 500 = **20 EUR**. The 10 EUR is analyst review time; the churn term is the probability the false alarm loses the client, times that client's value.
   - Cost per transaction = (sum of missed-fraud amounts + FP count x 20) / number of transactions.
7. **Threshold:** the threshold on calibrated probabilities with the lowest expected cost on validation, searched on a 0.001 grid. On ties the lowest threshold wins.
8. **Evaluation:** one pass on test. Metrics: PR-AUC, ROC-AUC, recall at precision >= 0.80, expected cost, confusion counts. 95% bootstrap intervals (500 resamples) on test.
9. **Sensitivity:** the same procedure repeated for false-alarm costs from 2 to 50 EUR.
10. **Explanation:** mean absolute SHAP values from LightGBM (`pred_contrib`).

The earlier version used fixed costs (missed fraud 100, false alarm 5). Its threshold, 0.029, is kept as a comparison.

## Results
All numbers from `results/results.json` (seed 42).

Model comparison (test set, 75 frauds):

| Model | Imbalance handling | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test recall at precision >= 0.80 |
|---|---|---|---|---|---|
| LightGBM | class weights (**selected**) | 0.786 | **0.800** | 0.975 | **0.76** |
| LightGBM | undersampling | 0.760 | 0.799 | 0.984 | 0.75 |
| Logistic regression | class weights | 0.756 | 0.747 | 0.982 | 0.69 |
| Logistic regression | undersampling | 0.729 | 0.752 | 0.984 | 0.60 |
| Logistic regression | none | 0.620 | 0.684 | 0.972 | 0.49 |
| LightGBM | none | 0.128 | 0.205 | 0.792 | 0.00 |

Selected model, test PR-AUC 0.800, 95% bootstrap interval [0.690, 0.868].

Threshold and cost on test (calibrated selected model; cost in EUR; FA = false alarm):

| Decision rule | Threshold | TP | FP | FN | Total cost | Cost per txn |
|---|---|---|---|---|---|---|
| Default | 0.5 | 57 | 7 | 18 | 2,778 | 0.0488 |
| Amount-based cost, chosen on validation | 0.084 | 57 | 7 | 18 | 2,778 | 0.0488 |
| Earlier fixed-cost threshold (100 / 5), chosen on validation | 0.029 | 60 | 36 | 15 | 3,118 | 0.0547 |

- **Saving vs 0.5: 0 EUR.** On validation the cost curve is flat from 0.084 up to 0.5. On test, the chosen threshold gives exactly the same decisions as 0.5 (same TP, FP and FN counts). The bootstrap interval of the saving is degenerate at zero for the same reason.
- **Saving vs the earlier fixed-cost threshold: 340 EUR on test (0.0060 per txn, 10.9% of its cost).** Its 95% bootstrap interval per transaction is [-0.0037, 0.0127]. **It includes zero**, so this saving is not established either.
- Reference only (not used for decisions): the best threshold on test is also 0.084.
- Calibration Brier score on test: 0.00045 raw, 0.00040 after isotonic. Calibration does not depend on costs.
- Top features by mean |SHAP|: V4, V8, V14, V12, V11.

Sensitivity to the false-alarm cost (FN = amount, test window savings vs 0.5, EUR):

| False-alarm cost (EUR) | Chosen threshold | Saving vs 0.5 (EUR, total) |
|---|---|---|
| 2 | 0.001 | +440 |
| 4 | 0.001 | -32 |
| 6 to 24 | 0.084 | 0 |
| 26 to 50 | 0.667 | about -950 to -970 |

**The chosen threshold jumps between three regimes as the false-alarm cost moves.** The 0.667 threshold is picked on validation and then costs about 950 to 970 EUR more than 0.5 on test. The validation set has only 57 frauds, and a few high-amount frauds drive the choice. That is the main weakness of this version. See Limits.

Figures:
- `figures/pr_curves_test.png`: precision-recall curves, all six models
- `figures/cost_curve_test.png`: expected cost against threshold, with 0.5, the amount-based and the earlier thresholds marked
- `figures/sensitivity_false_alarm_cost.png`: chosen threshold and test saving against the false-alarm cost
- `figures/calibration_test.png`: reliability before and after isotonic calibration
- `figures/feature_importance.png`: top 15 features

EDA: `notebooks/01_eda.ipynb` (exploration only).

## How to run
Windows PowerShell, Python 3.12:
```powershell
./tasks.ps1 setup       # creates .venv, installs package with dev extras
./tasks.ps1 download    # fetches the public CSV into data/raw/ (git-ignored)
./tasks.ps1 test        # ruff + pytest
./tasks.ps1 run         # full pipeline, writes results/results.json and figures/
./tasks.ps1 notebook    # re-executes the EDA notebook
```
Tested on a clean clone: not yet (no git clone in this build). To be done before publishing.

## Project structure
```
src/fraud_cost/   package: data, costs, metrics, models, calibration, explain, pipeline
config/           costs.toml (cost assumptions)
data/             download_data.py (raw CSV git-ignored)
notebooks/        EDA only
results/          results.json (numbers in this README)
figures/          saved plots
tests/            pytest: costs and metrics, data split, end-to-end smoke test
```

## Limits
- **Threshold instability:** with 57 validation frauds, the chosen threshold depends on a few high-amount frauds. It moves between 0.001, 0.084 and 0.667 across the false-alarm cost range. A single validation-chosen threshold is fragile here.
- **Saving not established:** the saving vs the earlier threshold has an interval that includes zero. The saving vs 0.5 is zero on this run.
- The model uses one threshold for all amounts. The cost-optimal rule depends on the amount (flag when p > FP / (FP + Amount)), which one threshold cannot express.
- Costs are the owner's placeholders. Currency is assumed to be EUR. Churn is a single probability times a single client value.
- Features are anonymised PCA components. Two days of 2013 data. No drift study. Fraud patterns in 2026 are unknown.
- Validation is used twice: model selection, and calibration plus threshold. Validation cost is therefore optimistic. Test is clean and used once.
- Hyperparameters are fixed, not tuned.
- Licence is secondary-sourced (see Data).
- This is a portfolio analysis, not a production fraud system.

## Next steps
- **Real-time scoring API** (owner's wish): serve the calibrated model and the cost-based decision rule over HTTP, with input validation and a latency check. Not started.
- Amount-aware decision rule (flag when p > FP / (FP + Amount)), evaluated with no fitted threshold, compared with the single threshold.
- Stabilise the threshold: repeated rolling time splits, or choose on pooled cross-validation folds.
- Sensitivity grid over both the false-alarm cost and the churn probability, with intervals.
- Tune LightGBM with nested validation; check whether undersampling helps once tuned.
- Cross-fit calibration so the validation cost is not optimistic.

## Licence
Code: MIT (see LICENSE). Data: see the Data section; licensed separately by its authors and not redistributed here.

## Built with AI assistance
Built with AI assistance; design, review and final decisions by Hachem Brahimi.

## Author note
Working on fraud at the Hack4Future hackathon taught me to stay vigilant, to investigate suspicious clients closely, and to build robust systems that prevent fraud rather than only detect it after the fact. Fraud cases are rare and often look very similar to normal transactions, so a default 0.5 threshold misses many of them. What struck me most is that a model can reach 99.8% accuracy and still catch almost nothing, which is why this project measures cost and PR-AUC instead of accuracy. A tool like this would be used by a bank's risk department to track and flag suspicious clients and transactions.
