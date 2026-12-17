# P2 · Machine Learning Model Development - baselines, tuning, cost-based evaluation and a model card

Capstone 2 turns Capstone 1's fraud datasets into a model a reviewer could approve. It is deliberately honest about the hard parts: a 2% positive rate where accuracy is meaningless, a validation set with only 34 frauds where small 'improvements' are noise, uncalibrated probabilities from class weighting, and a threshold that has to be chosen from business costs rather than left at 0.5. Every run is logged with its parameters, metrics and a data hash, and the result is a model card plus a registry entry waiting for approval. The [Advanced] step repeats the tuning with SageMaker Automatic Model Tuning and built-in XGBoost.

## Architecture

```mermaid
flowchart LR
  D[(P1 splits\ntrain / validation / test)] --> B[Baselines\nmajority, logistic, RF, GBM]
  B --> X[(experiments.jsonl\nparams, metrics, data hash)]
  D --> T[Random search\n24 trials, early stopping]
  T --> X
  T --> BP[best params]
  BP --> E[Final model\nthreshold from costs on validation]
  E --> TEST[Test once\nPR-AUC, cost, calibration,\nimportance, subgroups]
  TEST --> MC[Model card]
  TEST --> R[(Registry v1\nPendingManualApproval)]
  D -.-> AMT[SageMaker AMT\nXGBoost, Bayesian]
```

## Objectives

- Compare baselines (majority class, logistic regression, random forest, gradient boosting) with the right metric for a 2%-positive problem
- Log every run with parameters, metrics and a data hash so results are reproducible
- Tune hyperparameters with random search and early stopping, and judge gains against noise
- Choose a decision threshold from business costs on validation and evaluate once on the test set
- Check calibration, permutation importance and subgroup behaviour
- Write a model card and register the model version for approval
- [Advanced] Run the same tuning with SageMaker Automatic Model Tuning and built-in XGBoost

## Prerequisites

- Domain 2 lessons (D2-L01 to D2-L08) and labs D2-L02-LAB, D2-L05-LAB, D2-L07-LAB
- Capstone P1 (optional; P2 rebuilds P1's data if it is missing)
- Optional AWS step: uv sync --extra sagemaker, MLA_SAGEMAKER_ROLE_ARN, MLA_BUCKET

## Packages

`scikit-learn`, `pandas`, `numpy`, `joblib`, `sagemaker (optional AWS step)`

## AWS permissions (optional AWS steps only)

- sagemaker:CreateHyperParameterTuningJob, sagemaker:CreateTrainingJob, sagemaker:Describe*, sagemaker:ListTrainingJobsForHyperParameterTuningJob
- s3:PutObject, s3:GetObject on MLA_BUCKET; iam:PassRole on the SageMaker execution role

## Files

| File | Purpose |
|---|---|
| `src/common.py` | Data loading, metrics, business costs (FN $100, FP $5) and the experiment log |
| `src/prepare_data.py` | Copies Capstone 1 splits (or rebuilds them with P1's scripts) |
| `src/baselines.py` | Majority class, logistic regression, random forest and gradient boosting compared on validation PR-AUC |
| `src/tune.py` | Random search over 6 hyperparameters with early stopping; best_params.json |
| `src/evaluate.py` | Cost-based threshold on validation, single test evaluation, calibration table, permutation importance, subgroup check, model artifact |
| `src/model_card.py` | Model card markdown and a registry entry with metrics, threshold and data hash |
| `src/sagemaker_tuning_aws.py` | [AWS, billable] AMT with built-in XGBoost, Bayesian strategy, 8 jobs |
| `validate.py` | 13 checks: logging, reproducibility, metrics, cost, artifacts, registry |

## Configuration

Business costs are `COST_FN` and `COST_FP` in src/common.py. The search space is `SPACE` in src/tune.py. The AWS step needs `uv sync --extra sagemaker`, `MLA_SAGEMAKER_ROLE_ARN` and `MLA_BUCKET`.

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Prepare data (reuse Capstone 1 splits or rebuild them) | `python src/prepare_data.py` | local |
| 2 | Train and compare four baselines (experiment-logged) | `python src/baselines.py` | local |
| 3 | Random-search tuning with early stopping (24 trials) | `python src/tune.py` | local |
| 4 | Final evaluation - cost-based threshold, test metrics, calibration, importance, subgroups | `python src/evaluate.py` | local |
| 5 | Write the model card and register the version (PendingManualApproval) | `python src/model_card.py` | local |
| 6 | [Advanced] SageMaker Automatic Model Tuning with built-in XGBoost (8 jobs) | `python src/sagemaker_tuning_aws.py` | AWS, billable |

## Run it

```bash
aws-ml-course project P2                 # overview
aws-ml-course project run P2             # local steps
aws-ml-course project run P2 --step 2    # one step
aws-ml-course project validate P2
aws-ml-course project run P2 --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

1. **Baselines first.** The majority-class model has ~98% accuracy and PR-AUC equal to the fraud rate: that is the floor. Gradient boosting wins on PR-AUC even though logistic regression has a similar ROC-AUC, because ROC-AUC is dominated by the easy negatives.
2. **Tuning, with humility.** The best of 24 trials beats the baseline by ~0.03 PR-AUC, which is about the noise level with 34 validation frauds. The README's exercise asks you to quantify that with a bootstrap.
3. **Threshold from costs.** At t = 0.5 the model flags many legitimate transactions; the cost-optimal threshold picked on validation lowers total cost on test. The threshold is part of the model and is saved with it.
4. **Probabilities.** `class_weight='balanced'` makes scores rank well but overstates probabilities (see the calibration table). If downstream systems need real probabilities, calibrate (isotonic or Platt) on validation.
5. **Explain and check subgroups.** Amount and distance dominate. Recall is lower for online merchants, a finding the model card records for the approver.
6. **Register.** The version is registered as PendingManualApproval with its data hash and model card, the input to Capstone 3 and Capstone 4.

Exam angles: metric choice for imbalance, PR vs ROC, validation vs test discipline, AMT strategies and early stopping, experiment tracking, Model Registry approval, Clarify-style explainability and bias checks.

## Expected output

Baselines: gradient boosting best (validation PR-AUC ~0.26, ROC-AUC ~0.92); majority class PR-AUC ~0.015.
Tuning: best trial ~0.29 PR-AUC (within noise of the baseline: 34 validation frauds).
Test: PR-AUC ~0.52; the cost-optimal threshold (~0.68) costs less than t=0.5 and far less than flagging nothing.
Model card in output/model_card.md; version 1 registered as PendingManualApproval.

## Validation

`aws-ml-course project validate P2` runs `python validate.py`, which checks:

- Data prepared; 4 baselines and 20+ tuning trials logged with the same data hash
- Test PR-AUC well above the random baseline
- The cost-optimal threshold beats flagging nothing and costs no more than t = 0.5
- Subgroup and importance analysis present; model artifact saved
- Registry version pending approval with lineage; model card written

## Exercises

1. Bootstrap the validation set 1,000 times and compute a 95% interval for the PR-AUC difference between the best trial and the baseline. Is the tuning gain real?
2. Calibrate the final model with CalibratedClassifierCV (isotonic, cv='prefit') on validation and compare Brier scores.
3. Raise COST_FP to $25 (expensive reviews). How do the threshold, recall and total cost change?
4. Add a feature that helps online merchants (for example amount relative to the customer's median) and check whether the subgroup recall gap shrinks.

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: output/data/train.csv` | Run step 1 first; it rebuilds Capstone 1 data if needed |
| Metrics differ slightly from the expected output | scikit-learn versions differ; the validation checks use thresholds, not exact values |
| `data hash` check fails | You changed the data between runs; clean up and rerun all steps |
| AMT job fails with AccessDenied on S3 | The execution role needs read/write on MLA_BUCKET/p2/ |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course project run P2 --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course project cleanup P2         # local: python -m aws_ml_course.labkit clean
aws-ml-course project cleanup P2 --aws   # also deletes s3://MLA_BUCKET/p2/ (asks you to type 'delete')
```

**Cost:** Local steps are free. The optional AMT step runs 8 short training jobs on ml.m5.large (about $0.30 in total); training jobs stop billing when they finish. `cleanup --aws` deletes s3://MLA_BUCKET/p2/; your bucket is kept.
