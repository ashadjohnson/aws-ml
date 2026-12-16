# D2-L07 · Model Evaluation: Metrics, Confusion Matrices, ROC-AUC, and Cross-validation

> **Domain 2 · Task 2.3 Analyze and evaluate model performance** · ~90 minutes · Lab: `D2-L07-LAB`
> Exam scope: MLA-C02 and MLA-C01. One of the most heavily tested topics.

## 1. Lesson overview

Evaluation decides whether a model ships. You must pick metrics that match
the business cost of errors, compute them correctly, compare against a
baseline, estimate their uncertainty with cross-validation, and choose a
decision threshold. This lesson covers classification metrics (confusion
matrix, accuracy, precision, recall, specificity, F1, ROC-AUC, PR-AUC, log
loss), regression metrics (MAE, MSE, RMSE, R², MAPE), cross-validation
schemes, threshold selection, and comparing production variants.

## 2. Learning objectives

1. Compute every confusion-matrix metric by hand and from code.
2. Select metrics based on class balance and error costs.
3. Interpret ROC and precision-recall curves and AUC values.
4. Choose and compute regression metrics and explain their sensitivity to
   outliers.
5. Use k-fold, stratified and time-series cross-validation; select
   thresholds with cost analysis.

## 3. Technical foundations

### Confusion matrix (binary)

|  | Predicted positive | Predicted negative |
|---|---|---|
| **Actual positive** | TP | FN (Type II error) |
| **Actual negative** | FP (Type I error) | TN |

- **Accuracy** = (TP+TN)/N — misleading under imbalance.
- **Precision** (positive predictive value) = TP/(TP+FP) — "of those flagged,
  how many were right?" Optimise when **false positives are expensive**
  (spam filter blocking real email).
- **Recall** (sensitivity, TPR) = TP/(TP+FN) — "of real positives, how many
  did we catch?" Optimise when **false negatives are expensive** (cancer
  screening, fraud).
- **Specificity** (TNR) = TN/(TN+FP); **FPR** = 1 − specificity.
- **F1** = 2·P·R/(P+R) — harmonic mean; **Fβ** weights recall β times as much
  as precision.

### Threshold-free metrics

- **ROC curve:** TPR vs FPR across thresholds. **ROC-AUC** = probability a
  random positive scores higher than a random negative. 0.5 = random,
  1.0 = perfect. Insensitive to class balance — can look optimistic on
  highly imbalanced data.
- **Precision-recall curve / PR-AUC (average precision):** focuses on the
  positive class; baseline equals the positive rate. Preferred for rare
  events.
- **Log loss:** penalises confident wrong probabilities; evaluates
  calibration.

### Multiclass

Per-class precision/recall, then **macro** average (each class equal —
highlights minority classes), **weighted** (by support) or **micro** (pool
all decisions). Confusion matrices show which classes are confused.

### Regression metrics

- **MAE** = mean |y − ŷ| — same units, robust to outliers.
- **MSE** = mean (y − ŷ)²; **RMSE** = √MSE — same units, penalises large
  errors heavily.
- **R²** = 1 − SSE/SST — share of variance explained (can be negative).
- **MAPE** = mean |(y − ŷ)/y| — scale-free, undefined at y=0, biased toward
  under-forecasts. Use **WAPE/sMAPE** alternatives in forecasting.

## 4. Detailed explanations

### Choosing metrics by scenario

| Scenario | Primary metric | Why |
|---|---|---|
| Fraud detection (0.5% positive) | Recall at fixed precision, PR-AUC | Rare positives; missing fraud is costly |
| Spam filtering | Precision (high), then recall | Blocking legitimate email is costly |
| Medical screening | Recall/sensitivity | Missing disease is unacceptable; follow-up tests handle FPs |
| Ranking leads for a sales team with capacity for 100 calls | Precision@100 | Only the top of the list matters |
| House prices | RMSE or MAE | RMSE if large errors are especially bad |
| Demand forecasting | WAPE/MAPE, quantile loss | Business-friendly %, uncertainty |

### Threshold selection

Models output scores; the business needs decisions. Choose the threshold on
**validation data** by maximising expected value: `value = TP·benefit −
FP·cost_fp − FN·cost_fn`, or by meeting a constraint (precision ≥ 0.9). The
default 0.5 is rarely optimal for imbalanced problems.

### Cross-validation

- **k-fold:** split into k folds; train on k−1, validate on 1; average and
  report the standard deviation. k=5 or 10 typical.
- **Stratified k-fold:** preserves class ratios per fold (classification).
- **Group k-fold:** keeps an entity's rows in one fold.
- **Time-series split (rolling/expanding window):** validation always after
  training period.
- **Leave-one-out:** k = N; expensive, high variance.
- **Nested CV:** inner loop tunes hyperparameters, outer loop estimates
  generalisation — avoids optimistic bias from tuning.

### Comparing models in production (skill 2.3)

- **Shadow testing:** a new variant receives a copy of live traffic; its
  responses are logged, not returned (SageMaker shadow tests).
- **A/B testing (production variants):** traffic split by weights between
  variants; compare business and model metrics with statistical tests
  (D4-L02).
- **Baselines** for comparison: previous production model and a trivial model.

## 5. AWS service architecture

```
Pipeline: ProcessingStep (evaluate.py on test split) ─► evaluation.json (AUC, PR-AUC, F1, confusion matrix)
         ─► ConditionStep: AUC ≥ 0.80 and PR-AUC ≥ baseline+0.05 ─► RegisterModel (ModelMetrics → evaluation.json)
Training jobs emit metrics to CloudWatch (validation:auc); Autopilot/Canvas leaderboards show metrics.
Production: endpoint variants / shadow tests ─► CloudWatch metrics + Model Monitor model quality (D4)
```

## 6. Python implementation

Metrics from first principles and with scikit-learn (lab code):

```python
import numpy as np
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, mean_squared_error,
                             mean_absolute_error, r2_score)

def manual_metrics(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1)); fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0)); tn = np.sum((y_true == 0) & (y_pred == 0))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}

scores = model.predict_proba(X_val)[:, 1]
pred = (scores >= 0.5).astype(int)
assert np.isclose(manual_metrics(y_val, pred)["f1"], f1_score(y_val, pred))
print("ROC-AUC", roc_auc_score(y_val, scores), "PR-AUC", average_precision_score(y_val, scores))
```

Cost-based threshold:

```python
def best_threshold(y, scores, benefit_tp=200, cost_fp=10, cost_fn=200):
    best = (None, -np.inf)
    for t in np.linspace(0.01, 0.99, 99):
        p = scores >= t
        value = (benefit_tp * np.sum(p & (y == 1)) - cost_fp * np.sum(p & (y == 0))
                 - cost_fn * np.sum(~p & (y == 1)))
        if value > best[1]:
            best = (t, value)
    return best
```

Regression metrics:

```python
rmse = mean_squared_error(y_true, y_hat) ** 0.5
mae = mean_absolute_error(y_true, y_hat)
r2 = r2_score(y_true, y_hat)
```

## 7. AWS CLI implementation

```bash
# Final metrics of a training job
aws sagemaker describe-training-job --training-job-name <job> --query 'FinalMetricDataList'
# Metric history in CloudWatch (training jobs publish to /aws/sagemaker/TrainingJobs)
aws cloudwatch list-metrics --namespace /aws/sagemaker/TrainingJobs --dimensions Name=Host,Value=<job>/algo-1
# Evaluation report attached to a registered model version
aws sagemaker describe-model-package --model-package-name <arn> --query 'ModelMetrics.ModelQuality.Statistics.S3Uri'
```

## 8. Architecture diagram

```mermaid
flowchart LR
  M[Trained model] --> EV[Evaluation step<br/>test split only]
  EV --> J[(evaluation.json<br/>AUC, PR-AUC, F1, CM)]
  J --> C{Meets thresholds<br/>and beats baseline?}
  C -->|yes| R[Register model<br/>with metrics]
  C -->|no| STOP[Fail pipeline / notify]
  R --> SH[Shadow test vs production]
  SH --> AB[A/B production variants]
```

## 9. Practical engineering scenario

A fraud model reports 99.4% accuracy; the business is unhappy. The positive
rate is 0.6%: the model predicts "not fraud" almost always. The confusion
matrix shows recall 0.08. Switching the objective to PR-AUC, adding
`scale_pos_weight`, and choosing a threshold that maximises expected value
(each missed fraud costs $200; each false alarm costs $10 of analyst time)
yields recall 0.71 at precision 0.22 — accuracy drops to 98.2% but net value
rises substantially. Report: confusion matrix at the chosen threshold,
PR-AUC, ROC-AUC, expected value, and 5-fold CV standard deviation.

## 10. Hands-on lab

`aws-ml-course lab D2-L07-LAB`:

1. Train a model on the imbalanced transactions dataset.
2. Implement metrics by hand and verify against scikit-learn.
3. Compare accuracy vs PR-AUC vs ROC-AUC with and without class weighting.
4. Pick a cost-optimal threshold; produce the confusion matrix.
5. Evaluate a regression model (house prices) with MAE/RMSE/R².
6. Explain predictions with permutation importance and compute post-training
   bias metrics (links to D2-L08). Output: `output/evaluation.json`.

## 11. Common mistakes

- Reporting accuracy on imbalanced data.
- Comparing ROC-AUC across datasets with different prevalence and calling it
  "precision".
- Choosing the threshold on the test set.
- Using MAPE when actual values can be zero.
- Reporting a single CV mean without variance.
- Forgetting that F1 ignores true negatives.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| High ROC-AUC but poor precision in production | Extreme imbalance hides FPs | Use PR-AUC and precision at operating threshold |
| CV scores vary a lot across folds | Small data, non-stratified folds, leakage in some folds | Stratify, repeat CV, check groups |
| RMSE ≫ MAE | A few very large errors | Inspect outliers; consider robust loss |
| Validation metrics far above test | Overfitting to validation by repeated tuning | Nested CV, untouched test set |

## 13. Certification examination questions

**Q1.** A model classifies 1,000 transactions: TP=40, FP=60, FN=10, TN=890.
What are precision and recall?

A. Precision 0.40, recall 0.80
B. Precision 0.80, recall 0.40
C. Precision 0.93, recall 0.80
D. Precision 0.40, recall 0.94

<details><summary>Answer</summary>

**A.** Precision = 40/(40+60) = 0.40; recall = 40/(40+10) = 0.80.
</details>

**Q2.** A disease screening model must miss as few sick patients as possible.
Which metric should be prioritised?

A. Precision
B. Recall
C. Specificity
D. Accuracy

<details><summary>Answer</summary>

**B.** Recall measures the share of actual positives detected (minimises FNs).
</details>

**Q3.** For a dataset with 0.1% positive class, which metric BEST reflects
the model's ability to identify positives?

A. Accuracy
B. ROC-AUC
C. Area under the precision-recall curve
D. R²

<details><summary>Answer</summary>

**C.** PR-AUC focuses on positive-class performance and is more informative
than ROC-AUC under extreme imbalance. Accuracy is misleading; R² is for
regression.
</details>

## 14. Knowledge assessment

1. Define specificity and give a use case where it matters.
2. Why is RMSE more sensitive to outliers than MAE?
3. When is time-series CV required?

<details><summary>Model answers</summary>

1. TN/(TN+FP): share of negatives correctly identified. Matters when false
   alarms are costly, e.g. confirmatory tests or blocking legitimate users.
2. Errors are squared before averaging, so large errors dominate.
3. Whenever the model predicts future values or data has temporal dependence;
   validation folds must come after training folds.
</details>

Interactive: `aws-ml-course quiz D2-L07`.

## 15. Key takeaways

- Learn the confusion matrix formulas cold; precision for FP cost, recall for
  FN cost, F1 to balance.
- ROC-AUC is threshold- and prevalence-independent; PR-AUC for rare events.
- RMSE punishes big errors; MAE is robust; R² explains variance.
- Use stratified/group/time-series CV as appropriate; choose thresholds with
  business costs on validation data.

## 16. Official documentation and references

- SageMaker model evaluation metrics (Autopilot): https://docs.aws.amazon.com/sagemaker/latest/dg/autopilot-metrics-validation.html
- Monitoring training metrics: https://docs.aws.amazon.com/sagemaker/latest/dg/training-metrics.html
- Shadow tests: https://docs.aws.amazon.com/sagemaker/latest/dg/shadow-tests.html
- Production variants (A/B testing): https://docs.aws.amazon.com/sagemaker/latest/dg/model-ab-testing.html
- scikit-learn model evaluation: https://scikit-learn.org/stable/modules/model_evaluation.html
