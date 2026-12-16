# D2-L07-LAB · Evaluate models - metrics from scratch, imbalance, cost-based thresholds, regression, explainability and bias

Accompanies lessons **D2-L07** (model evaluation) and **D2-L08** (explainability and bias). Local, free, about 10 seconds.

## Objectives

- Implement the confusion matrix, precision, recall, F1, ROC AUC and PR AUC by hand and verify against scikit-learn
- Show why accuracy misleads on imbalanced data and how class weighting changes PR AUC
- Choose a decision threshold that minimizes business cost
- Evaluate a regression model with MAE, RMSE and R squared
- Explain a model with permutation importance and compute post-training bias metrics (DPPL, DI, RD, AD)

## Prerequisites

- Lessons D2-L07, D2-L08

## Packages

`scikit-learn`, `pandas`, `numpy`

## Files

| File | Purpose |
|---|---|
| `src/train_fraud.py` | Step 1: time-split fraud model -> `output/fraud_scores.csv` |
| `src/metrics_scratch.py` | Step 2: confusion matrix, precision, recall, F1, ROC AUC (Mann-Whitney) and average precision from scratch |
| `src/imbalance.py` | Step 3: dummy vs logistic vs gradient boosting, with and without `class_weight='balanced'` |
| `src/threshold.py` | Step 4: expected-cost curve over thresholds (`--cost-fn`, `--cost-fp`) |
| `src/regression.py` | Step 5: MAE, RMSE, R2, MAPE for baseline, linear and boosted regressors |
| `src/explain_bias.py` | Step 6: permutation importance and DPPL, DI, RD, AD for `age_group = under_30` |
| `src/report.py` | Writes `output/evaluation.json` |
| `validate.py` | Checks the report |

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Train a fraud model on imbalanced transactions | `python src/train_fraud.py` | local |
| 2 | Metrics from scratch vs scikit-learn | `python src/metrics_scratch.py` | local |
| 3 | Accuracy vs PR AUC vs ROC AUC, with and without class weights | `python src/imbalance.py` | local |
| 4 | Cost-optimal threshold and confusion matrix | `python src/threshold.py --cost-fn 500 --cost-fp 10` | local |
| 5 | Regression metrics on house prices | `python src/regression.py` | local |
| 6 | Permutation importance and post-training bias; write evaluation.json | `python src/explain_bias.py && python src/report.py` | local |

## Run it

```bash
aws-ml-course lab D2-L07-LAB                 # overview
aws-ml-course lab run D2-L07-LAB             # local steps
aws-ml-course lab run D2-L07-LAB --step 2    # one step
aws-ml-course lab validate D2-L07-LAB
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

ROC AUC is the probability that a random positive scores above a random negative, so it ignores class balance; PR AUC (average precision) starts at the positive rate and is the better summary for rare-event problems. A threshold is a business decision: with a missed fraud costing 50x a review, the cost-minimizing threshold sits far below 0.5. Post-training bias metrics use the model's *predicted* labels: DPPL and DI compare favourable-outcome rates between facets, RD compares recall, AD compares accuracy. Compare them with the pre-training metrics (CI, DPL) from D1-L06-LAB.

## Expected output

Hand-written metrics match scikit-learn to 6 decimals.
A model that predicts "not fraud" for everything has ~98% accuracy and PR AUC ~0.02.
The cost-optimal threshold is far below 0.5 when a missed fraud costs 50x a false alarm.

## Validation

`aws-ml-course lab validate D2-L07-LAB` runs `python validate.py`, which checks:

- hand-written metrics match scikit-learn
- the majority-class baseline has high accuracy but near-zero PR AUC
- the cost-optimal threshold is below 0.5 and lowers cost
- regression R2 is high for the model and about 0 for the baseline; RMSE >= MAE
- bias metrics and permutation importance are present

## Exercises

1. Rerun step 4 with `--cost-fn 50 --cost-fp 10`. How does the threshold move?
2. Add a calibration check (`sklearn.calibration.calibration_curve`) for the fraud model.
3. In step 6, change the threshold to 0.5 and recompute DI. Why do bias metrics depend on the threshold?

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: output/fraud_scores.csv` | Run step 1 first |
| Metric mismatch in step 2 | Check how ties are handled; scikit-learn evaluates each distinct score once |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D2-L07-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D2-L07-LAB         # local: python -m aws_ml_course.labkit clean
```

**Cost:** free (local only).
