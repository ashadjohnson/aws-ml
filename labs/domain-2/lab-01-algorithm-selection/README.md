# D2-L02-LAB · Frame problems and compare algorithms - baselines, cross-validation, bias/variance, clustering

Accompanies lessons **D2-L01** (framing ML problems) and **D2-L02** (core algorithms). Local, free, and runs in about 15 seconds.

## Objectives

- Infer the ML problem type from a target column and compute a naive baseline for each dataset
- Cross-validate linear, tree, ensemble and neural network models on the same folds
- Observe underfitting and overfitting as decision-tree depth grows
- Choose the number of k-means clusters with the silhouette score

## Prerequisites

- Lessons D2-L01, D2-L02

## Packages

`scikit-learn`, `pandas`, `numpy`, `xgboost (optional)`

## Files

| File | Purpose |
|---|---|
| `src/common.py` | Loads churn and one-hot encodes categoricals |
| `src/problem_types.py` | Step 1: target -> problem type, naive baselines -> `output/problem_types.json` |
| `src/compare_models.py` | Step 2: identical 5-fold CV for baseline, logistic regression, tree, random forest, gradient boosting, MLP, XGBoost (if installed) -> `output/cv_results.json` |
| `src/depth_curve.py` | Step 3: `validation_curve` over `max_depth` with a bias/variance diagnosis -> `output/depth_curve.json` |
| `src/clustering.py` | Step 4: k-means for k = 2..7 with inertia and silhouette, plus cluster profiles -> `output/clustering.json` |
| `src/report.py` | Step 5: `output/model_comparison.json` |
| `validate.py` | Checks the report |

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Infer problem types and compute baselines | `python src/problem_types.py` | local |
| 2 | Cross-validate candidate algorithms on churn | `python src/compare_models.py` | local |
| 3 | Tree depth vs train/validation score | `python src/depth_curve.py` | local |
| 4 | k-means and silhouette | `python src/clustering.py` | local |
| 5 | Write the comparison report | `python src/report.py` | local |

## Run it

```bash
aws-ml-course lab D2-L02-LAB                 # overview
aws-ml-course lab run D2-L02-LAB             # local steps
aws-ml-course lab run D2-L02-LAB --step 2    # one step
aws-ml-course lab validate D2-L02-LAB
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

Always start with a baseline: a model that does not beat 'predict the majority class' (AUC 0.5) or 'predict the mean' (RMSE = standard deviation) has learned nothing. Compare algorithms on the *same* folds and report the spread (`auc_std`), not just the mean. The depth sweep is the classic bias-variance picture: shallow trees underfit (both scores low), deep trees overfit (train near 1.0, validation falling). The synthetic churn signal is mostly linear in the features, so logistic regression does very well; on data with interactions and non-linear effects, tree ensembles usually win.

## Expected output

churn -> binary classification, house prices -> regression, sensors -> anomaly detection (unsupervised).
Every model beats the 0.5 AUC baseline; on this mostly linear synthetic signal, logistic regression
is as good as or better than the ensembles - simpler models win when the signal is simple.
Train AUC rises with depth while validation AUC peaks then falls (overfitting).

## Validation

`aws-ml-course lab validate D2-L02-LAB` runs `python validate.py`, which checks:

- problem types are inferred correctly for all three datasets
- the baseline AUC is exactly 0.5 and the best model clearly beats it
- the depth curve shows overfitting
- k is chosen by silhouette

## Exercises

1. Install XGBoost (`uv pip install xgboost`) and rerun step 2.
2. Add `class_weight='balanced'` to the tree and random forest. What happens to PR AUC?
3. In step 4, add `age` to the clustering features without scaling it. Why do the clusters change?

## Troubleshooting

| Problem | Fix |
|---|---|
| Step 2 is slow | Reduce `n_estimators` or remove the MLP; everything is CPU-only |
| `ConvergenceWarning` from the MLP | Harmless here; increase `max_iter` to remove it |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D2-L02-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D2-L02-LAB         # local: python -m aws_ml_course.labkit clean
```

**Cost:** free (local only).
