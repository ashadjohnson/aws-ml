# D2-L05 · Hyperparameter Optimization, Regularization, Overfitting and Underfitting

> **Domain 2 · Tasks 2.2, 2.3** · ~75 minutes · Lab: `D2-L05-LAB`
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

Hyperparameters are settings chosen *before* training (learning rate, tree
depth, regularisation strength); parameters are learned (weights, splits).
Good hyperparameters are the difference between an underfit, a well-fit and
an overfit model. This lesson explains how to diagnose fit with learning and
validation curves, the regularisation tools for each model family, and the
search strategies — grid, random, Bayesian and Hyperband — implemented by
**SageMaker Automatic Model Tuning (AMT)**, including warm start, early
stopping and cost controls.

## 2. Learning objectives

1. Diagnose underfitting and overfitting from training/validation metrics and
   learning curves.
2. Apply regularisation: L1/L2, dropout, early stopping, tree constraints,
   data augmentation, ensembling.
3. Compare grid, random, Bayesian and Hyperband search, and pick one.
4. Configure SageMaker AMT: objective metric, ranges and scaling types,
   max jobs, parallel jobs, early stopping, warm start.
5. Recognise catastrophic forgetting and convergence problems.

## 3. Technical foundations

### Diagnosing fit

| Pattern | Training error | Validation error | Diagnosis | Remedies |
|---|---|---|---|---|
| Underfitting (high bias) | High | High (≈ training) | Model too simple / weak features | More complex model, more features, less regularisation, train longer |
| Good fit | Low | Low (small gap) | — | — |
| Overfitting (high variance) | Very low | Much higher | Memorising noise | More data, regularisation, simpler model, early stopping, feature selection, augmentation |

**Learning curves** plot error against training-set size: if both curves
plateau high and close together → bias; if a big gap that shrinks with more
data → variance (more data helps). **Validation curves** plot error against a
hyperparameter (e.g. depth) to find the sweet spot.

### Regularisation toolbox

- **L2 (ridge / weight decay):** penalty `λ Σ w²` shrinks weights smoothly.
- **L1 (lasso):** penalty `λ Σ |w|` produces sparse weights (feature selection).
- **Elastic net:** both. In scikit-learn, `C` is the *inverse* of
  regularisation strength (smaller C → stronger).
- **Dropout:** randomly zero activations during training (NNs).
- **Early stopping:** stop when validation stops improving.
- **Tree constraints:** `max_depth`, `min_child_weight`/`min_samples_leaf`,
  `gamma`, subsampling.
- **Data augmentation, ensembling (bagging), batch normalisation.**

### Convergence issues

Loss diverging (NaN) → learning rate too high, exploding gradients (use
gradient clipping), bad input scaling. Loss flat → learning rate too low,
vanishing gradients, dead ReLUs, bug in labels. **Catastrophic forgetting**:
fine-tuning a pre-trained model on new data erases previous capabilities —
mitigate with lower learning rates, fewer epochs, freezing layers, mixing in
original data, or parameter-efficient fine-tuning (LoRA) (D2-L09).

## 4. Detailed explanations

### Search strategies

| Strategy | How | Pros | Cons |
|---|---|---|---|
| Grid | All combinations of listed values | Exhaustive, reproducible, easy to parallelise | Explodes combinatorially; wastes trials on unimportant parameters |
| Random | Sample from distributions | Better than grid in high dimensions (important params get more distinct values); fully parallel | No learning from previous trials |
| Bayesian | Surrogate model (e.g. Gaussian process) predicts promising configs; balances exploration/exploitation | Fewer trials for same quality | Sequential nature limits parallelism |
| Hyperband | Starts many configs with small budgets (epochs), promotes the best (successive halving) | Very efficient for iterative models; built-in early stopping | Needs a resource dimension (epochs/iterations) |

SageMaker AMT supports **Bayesian** (default), **Random**, **Grid** and
**Hyperband**. Key settings:

- **Objective metric** (name + `Maximize`/`Minimize`), emitted by the
  algorithm or captured with a regex from logs.
- **Parameter ranges:** `ContinuousParameter`, `IntegerParameter`,
  `CategoricalParameter`; **scaling type** `Auto | Linear | Logarithmic |
  ReverseLogarithmic` — use logarithmic for learning rate or regularisation
  spanning orders of magnitude (1e-5 to 1e-1).
- **`max_jobs`** (total budget) and **`max_parallel_jobs`** (Bayesian search
  learns better with lower parallelism).
- **Early stopping** (`early_stopping_type="Auto"`) stops trials unlikely to
  beat the best (for algorithms emitting per-epoch metrics).
- **Warm start** (`IDENTICAL_DATA_AND_ALGORITHM` or `TRANSFER_LEARNING`)
  reuses knowledge from previous tuning jobs.
- **Completion criteria:** stop when the objective stops improving or a target
  value is reached.

### What to tune first

XGBoost: `eta` + `num_round` (with early stopping), `max_depth`,
`min_child_weight`, `subsample`, `colsample_bytree`, `alpha/lambda`.
Neural networks: learning rate (most important), batch size, layers/units,
dropout, weight decay. Logistic regression: `C`, penalty type.

## 5. AWS service architecture

```
HyperparameterTuner (SDK) ─CreateHyperParameterTuningJob─► SageMaker AMT
    strategy: Bayesian | Random | Grid | Hyperband
    for each trial → training job (own instances, logs, metrics)
       metric "validation:auc" → AMT surrogate → next configuration
    early stopping / completion criteria
    best training job → model.tar.gz → deploy or register
Warm start: parent tuning jobs → new tuning job
```

Each trial is an ordinary training job, so all training costs apply per
trial: budget = `max_jobs × average trial cost`.

## 6. Python implementation

Local comparison of search strategies (lab code):

```python
from scipy.stats import loguniform, randint
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, HalvingRandomSearchCV, StratifiedKFold
from sklearn.experimental import enable_halving_search_cv  # noqa: F401  (needed for Halving*)
from sklearn.ensemble import HistGradientBoostingClassifier

cv = StratifiedKFold(5, shuffle=True, random_state=0)
base = HistGradientBoostingClassifier(random_state=0)

grid = GridSearchCV(base, {"learning_rate": [0.03, 0.1, 0.3], "max_depth": [3, 5, None]},
                    cv=cv, scoring="roc_auc").fit(X, y)
rand = RandomizedSearchCV(base, {"learning_rate": loguniform(1e-2, 0.5), "max_depth": randint(2, 10),
                                 "l2_regularization": loguniform(1e-4, 10)},
                          n_iter=9, cv=cv, scoring="roc_auc", random_state=0).fit(X, y)
halving = HalvingRandomSearchCV(base, {"learning_rate": loguniform(1e-2, 0.5), "max_depth": randint(2, 10)},
                                resource="max_iter", max_resources=400, cv=cv, scoring="roc_auc",
                                random_state=0).fit(X, y)   # Hyperband-like successive halving
```

The lab prints best score and number of model fits for each strategy so you
can see the efficiency differences.

SageMaker AMT for the built-in XGBoost estimator:

```python
from sagemaker.tuner import HyperparameterTuner, ContinuousParameter, IntegerParameter

ranges = {
    "eta": ContinuousParameter(0.01, 0.3, scaling_type="Logarithmic"),
    "max_depth": IntegerParameter(3, 10),
    "min_child_weight": ContinuousParameter(1, 10),
    "subsample": ContinuousParameter(0.5, 1.0),
    "alpha": ContinuousParameter(1e-3, 10, scaling_type="Logarithmic"),
}
tuner = HyperparameterTuner(xgb_estimator, objective_metric_name="validation:auc", objective_type="Maximize",
                            hyperparameter_ranges=ranges, strategy="Bayesian",
                            max_jobs=20, max_parallel_jobs=2, early_stopping_type="Auto")
tuner.fit({"train": train_input, "validation": val_input})
print(tuner.best_training_job())
```

## 7. AWS CLI implementation

```bash
aws sagemaker list-hyper-parameter-tuning-jobs --sort-by CreationTime --max-results 5
aws sagemaker describe-hyper-parameter-tuning-job --hyper-parameter-tuning-job-name <job> \
  --query '{Status:HyperParameterTuningJobStatus,Counts:TrainingJobStatusCounters,Best:BestTrainingJob.{Name:TrainingJobName,Metric:FinalHyperParameterTuningJobObjectiveMetric,HP:TunedHyperParameters}}'
aws sagemaker list-training-jobs-for-hyper-parameter-tuning-job --hyper-parameter-tuning-job-name <job> \
  --sort-by FinalObjectiveMetricValue --sort-order Descending --max-results 5
aws sagemaker stop-hyper-parameter-tuning-job --hyper-parameter-tuning-job-name <job>
```

## 8. Architecture diagram

```mermaid
flowchart LR
  T[Tuning job<br/>Bayesian, max_jobs=20, parallel=2] --> J1[Trial 1]
  T --> J2[Trial 2]
  J1 -->|validation:auc| SUR[Surrogate model]
  J2 -->|validation:auc| SUR
  SUR -->|next configs| J3[Trial 3..20]
  J3 -->|early stop poor trials| X[Stopped]
  SUR --> BEST[Best training job] --> REG[Model Registry]
```

## 9. Practical engineering scenario

A team ran a grid search over 6 hyperparameters × 5 values (15,625 trials)
— impossible. They switch to Bayesian AMT with log-scaled ranges for `eta`
and `alpha`, `max_jobs=40`, `max_parallel_jobs=4`, and early stopping. After
40 trials the best AUC is 0.874 versus 0.869 from the default configuration.
Next month they **warm start** from the previous tuning job
(`IDENTICAL_DATA_AND_ALGORITHM` changes to `TRANSFER_LEARNING` because the
data changed), reaching the same quality in 15 trials.

## 10. Hands-on lab

`aws-ml-course lab D2-L05-LAB`:

1. Produce a validation curve for tree depth and identify under/overfitting.
2. Produce a learning curve and decide whether more data would help.
3. Compare grid, random and successive-halving search: best score vs number
   of fits.
4. Show L1 vs L2 logistic regression sparsity as `C` changes.
5. Write a SageMaker AMT configuration JSON (`output/tuning_config.json`) for
   the same search space; validation checks it.

## 11. Common mistakes

- Tuning on the test set.
- Linear scaling for learning rate over 1e-5 to 1 (most samples land near 1).
- Very high `max_parallel_jobs` with Bayesian search (little learning).
- No early stopping on iterative algorithms.
- Treating "more regularisation" as the fix for underfitting (it worsens it).
- Forgetting that each tuning trial is billed as a training job.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Tuning job fails "metric not found" | Objective name/regex doesn't match logs | Check `metric_definitions` and printed format |
| All trials similar score | Ranges too narrow or parameters unimportant | Widen ranges; tune different parameters |
| Best trial at range boundary | Optimum outside range | Extend range in that direction |
| Loss becomes NaN | LR too high, exploding gradients | Lower LR, gradient clipping, scale inputs |
| Fine-tuned model lost general ability | Catastrophic forgetting | Lower LR, fewer epochs, freeze layers, mix original data, LoRA |

## 13. Certification examination questions

**Q1.** A model has 65% training accuracy and 64% validation accuracy on a
problem where 90% is achievable. What is the problem and the BEST fix?

A. Overfitting; add dropout.
B. Underfitting; increase model capacity or add features.
C. Overfitting; collect more data.
D. Data leakage; remove features.

<details><summary>Answer</summary>

**B.** Both errors are high and close: high bias. Regularisation (A) or more
data (C) target variance.
</details>

**Q2.** Which SageMaker AMT configuration is MOST appropriate for a learning
rate between 0.0001 and 0.1?

A. IntegerParameter with Linear scaling
B. ContinuousParameter with Logarithmic scaling
C. CategoricalParameter with 3 values
D. ContinuousParameter with ReverseLogarithmic scaling

<details><summary>Answer</summary>

**B.** Values spanning orders of magnitude should be searched in log space.
Reverse logarithmic suits ranges close to 1 (e.g. momentum 0.9–0.999).
</details>

**Q3.** A team wants to find good hyperparameters for a deep learning model
with the fewest total training epochs, stopping poor configurations early.
Which strategy?

A. Grid search
B. Random search
C. Hyperband
D. Manual tuning

<details><summary>Answer</summary>

**C.** Hyperband allocates small budgets to many configurations and promotes
the best, terminating poor ones early.
</details>

## 14. Knowledge assessment

1. What does a large, shrinking gap between training and validation learning
   curves tell you?
2. Why can random search beat grid search with the same budget?
3. What is warm start in AMT?

<details><summary>Model answers</summary>

1. High variance (overfitting); more training data is likely to help.
2. With several parameters of which few matter, random search tries more
   distinct values of the important ones; grid repeats the same few values.
3. Seeding a new tuning job with results from previous tuning jobs (identical
   data/algorithm or transfer learning) so it converges with fewer trials.
</details>

Interactive: `aws-ml-course quiz D2-L05`.

## 15. Key takeaways

- Underfit: both errors high → add capacity/features. Overfit: big gap →
  regularise, simplify, more data, early stopping.
- L1 sparse, L2 smooth shrinkage; dropout for NNs; depth/child weight for trees.
- AMT: Bayesian default; random/grid/Hyperband available; log scaling for
  wide ranges; early stopping; warm start; every trial costs a training job.

## 16. Official documentation and references

- Automatic Model Tuning: https://docs.aws.amazon.com/sagemaker/latest/dg/automatic-model-tuning.html
- Tuning strategies: https://docs.aws.amazon.com/sagemaker/latest/dg/automatic-model-tuning-how-it-works.html
- Define hyperparameter ranges: https://docs.aws.amazon.com/sagemaker/latest/dg/automatic-model-tuning-define-ranges.html
- Early stopping: https://docs.aws.amazon.com/sagemaker/latest/dg/automatic-model-tuning-early-stopping.html
- Warm start: https://docs.aws.amazon.com/sagemaker/latest/dg/automatic-model-tuning-warm-start.html
- scikit-learn hyperparameter search: https://scikit-learn.org/stable/modules/grid_search.html
