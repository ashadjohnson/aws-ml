# D2-L05-LAB · Hyperparameter optimization and regularization - curves, search strategies, AMT configuration

Accompanies lessons **D2-L05** (hyperparameter optimization and regularization) and **D2-L06** (experiment tracking). Local and free; about 30 seconds.

## Objectives

- Diagnose under- and overfitting with a validation curve and decide if more data helps with a learning curve
- Compare grid search, random search and successive halving by best score and number of fits
- Show how L1 regularization produces sparse models while L2 shrinks weights
- Record every trial in output/trials.jsonl like an experiment tracker
- Write a SageMaker automatic model tuning (AMT) configuration for the same search space

## Prerequisites

- Lessons D2-L05 (and D2-L06 for experiment tracking)

## Packages

`scikit-learn`, `pandas`, `numpy`

## Files

| File | Purpose |
|---|---|
| `src/common.py` | Loads and encodes churn |
| `src/curves.py` | Steps 1-2: `validation` and `learning` curves -> `output/validation_curve.json`, `output/learning_curve.json` |
| `src/search_compare.py` | Step 3: GridSearchCV vs RandomizedSearchCV vs HalvingRandomSearchCV; every trial -> `output/trials.jsonl` |
| `src/regularization.py` | Step 4: L1 vs L2 logistic regression across C, with 8 pure-noise columns -> `output/regularization.json` |
| `src/amt_config.py` | Step 5: `CreateHyperParameterTuningJob` configuration -> `output/tuning_config.json` |
| `validate.py` | Checks outputs |

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Validation curve for max_depth | `python src/curves.py validation` | local |
| 2 | Learning curve | `python src/curves.py learning` | local |
| 3 | Grid vs random vs successive halving | `python src/search_compare.py` | local |
| 4 | L1 vs L2 regularization path | `python src/regularization.py` | local |
| 5 | Write the AMT tuning configuration | `python src/amt_config.py` | local |

## Run it

```bash
aws-ml-course lab D2-L05-LAB                 # overview
aws-ml-course lab run D2-L05-LAB             # local steps
aws-ml-course lab run D2-L05-LAB --step 2    # one step
aws-ml-course lab validate D2-L05-LAB
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

A validation curve varies model complexity: a growing train-validation gap means variance (regularize); both scores low means bias (more capacity or features). A learning curve varies data size: if validation still rises at the right edge, more data helps. Random search beats grid search when only a few hyperparameters matter, because it tries more distinct values of each. Successive halving (like SageMaker AMT's Hyperband strategy) evaluates many candidates on small budgets and promotes only the best, so `work_rows_x_fits` is much lower. In AMT, learning rates use `Logarithmic` scaling and the objective metric must match a `MetricDefinitions` regex. `output/trials.jsonl` is a minimal experiment log; SageMaker Experiments or managed MLflow store the same information with lineage.

## Expected output

Validation AUC peaks at a moderate depth; the learning curve flattens (more data helps little).
Random search and successive halving reach a score close to grid search with fewer full fits.
L1 drives coefficients to exactly zero as C decreases; L2 keeps them all non-zero.

## Validation

`aws-ml-course lab validate D2-L05-LAB` runs `python validate.py`, which checks:

- the train/validation gap grows with depth
- the learning curve was computed
- random search evaluated fewer candidates and stayed within 0.02 AUC of grid search
- successive halving used less compute than grid search
- all trials are recorded
- L1 produces sparser models than L2
- the AMT objective is `validation:auc` with a log-scaled learning rate

## Exercises

1. Increase random search to `n_iter=32`. Is the extra compute worth it?
2. Add `l2_regularization` to the search space.
3. Change the AMT strategy to `Hyperband` and remove `TrainingJobEarlyStoppingType` (Hyperband has its own early stopping).

## Troubleshooting

| Problem | Fix |
|---|---|
| Step 3 slow on small machines | Lower the grid or set `n_jobs=1` |
| `FutureWarning` about `C`/`penalty` | Handled by `labkit.logistic_regression` (alpha = 1/C on newer scikit-learn) |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D2-L05-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D2-L05-LAB         # local: python -m aws_ml_course.labkit clean
```

**Cost:** free (local only).
