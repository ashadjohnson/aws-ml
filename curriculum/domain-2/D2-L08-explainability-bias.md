# D2-L08 · Explainability, Bias and Fairness, Debugger, and Shadow Testing

> **Domain 2 · Task 2.3** · ~60 minutes · Related lab: `D2-L07-LAB`
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

Accuracy is not enough. Stakeholders ask *why* a model decided something,
regulators ask whether it treats groups fairly, and engineers ask why
training is not converging. This lesson covers **SageMaker Clarify** for
explainability (SHAP feature attributions, partial dependence) and
post-training bias metrics, **SageMaker Debugger** for training
diagnostics, and safe comparison of new models through **shadow testing**.

## 2. Learning objectives

1. Explain global vs local explanations and how SHAP values work.
2. Compute and interpret post-training bias metrics (DPPL, DI, AD, RD, TE…).
3. Configure a Clarify explainability/bias job and read the report.
4. Use SageMaker Debugger built-in rules (vanishing gradients, overfitting,
   loss not decreasing) and Profiler for resource bottlenecks.
5. Validate a new model with shadow testing before exposing customers.

## 3. Technical foundations

### Explainability

- **Global:** which features matter overall (mean |SHAP|, permutation
  importance).
- **Local:** why *this* prediction (SHAP values for one row, counterfactuals).
- **SHAP (SHapley Additive exPlanations):** from cooperative game theory;
  each feature's contribution is its average marginal effect over all
  feature coalitions, relative to a **baseline** (reference input).
  Attributions sum to `prediction − baseline prediction`. Clarify uses
  **Kernel SHAP** (model-agnostic) with a configurable baseline and number of
  samples.
- **Permutation importance:** drop in metric when a feature's values are
  shuffled — simple, model-agnostic; misleading with correlated features.
- **Partial dependence plots (PDP):** average prediction as a feature varies.

### Post-training bias metrics (Clarify)

With facets *a* (reference) and *d* (sensitive group), predicted labels ŷ:

| Metric | Definition (intuition) | Fair value |
|---|---|---|
| DPPL — Difference in Positive Proportions in Predicted labels | q̂_a − q̂_d | 0 |
| DI — Disparate Impact | q̂_d / q̂_a (the "four-fifths rule" flags < 0.8) | 1 |
| AD — Accuracy Difference | Acc_a − Acc_d | 0 |
| RD — Recall Difference | Recall_a − Recall_d (equal opportunity) | 0 |
| DAR/DRR — Difference in Acceptance/Rejection Rates | precision/NPV differences | 0 |
| TE — Treatment Equality | difference in FN/FP ratios | 0 |
| CDDPL | Conditional demographic disparity in predictions | 0 |
| FT — Flip Test | do predictions change when facet value flips for similar individuals | 0 |

Different fairness definitions can conflict; choose with domain and legal
experts.

## 4. Detailed explanations

### SageMaker Clarify

Clarify runs as a processing job:

- **Pre-training bias** (data only; D1-L08).
- **Post-training bias** (needs a model: Clarify spins up a **shadow
  endpoint** from your model to get predictions, or uses a predicted label
  column).
- **Explainability:** SHAP (tabular, NLP, computer vision), PDP; reports in
  S3 and Studio; integrates with **Model Monitor** for bias drift and
  feature-attribution drift (D4-L01), with **Autopilot**, and with **online
  explainability** (real-time SHAP per inference request on an endpoint).
- **FM evaluation** (C02, D2-L10): Clarify/fmeval powers Bedrock and
  SageMaker FM evaluations.

### SageMaker Debugger and Profiler

Debugger captures tensors (weights, gradients, losses) during training
(framework hooks) and evaluates **built-in rules** in parallel:
`VanishingGradient`, `ExplodingTensor`, `Overfit`, `Overtraining`,
`LossNotDecreasing`, `PoorWeightInitialization`, `DeadRelu`,
`ClassImbalance`, `CheckInputImages` … Rules can trigger actions (stop the
training job, send SNS/email) — saving money on doomed runs. **Profiler**
records system metrics (CPU/GPU utilisation, memory, I/O) and framework
metrics to find bottlenecks (`LowGPUUtilization`, `CPUBottleneck`,
`IOBottleneck`).

### Shadow testing

Deploy a **shadow variant** alongside production: SageMaker mirrors a
percentage of production requests to it; responses are logged (data capture)
but not returned to users. Compare latency, errors and prediction
distributions before promoting. Safer than A/B testing because users never
see shadow outputs. (Offline replay of captured traffic is an alternative.)

## 5. AWS service architecture

```
Clarify processing job
  inputs: dataset (S3), model name → temporary shadow endpoint, analysis_config.json
  outputs: s3://…/clarify/{analysis.json, report.pdf}  → Studio, Model Registry (ModelMetrics: Bias, Explainability)
Training job + Debugger hook ─tensors─► S3 ◄─ rule evaluation containers ─► CloudWatch Events/EventBridge → stop job / SNS
Production endpoint ──mirror x%──► shadow variant (logs only) ─► compare metrics ─► promote / reject
```

## 6. Python implementation

Local explainability and bias (lab code):

```python
import numpy as np, pandas as pd
from sklearn.inspection import permutation_importance

imp = permutation_importance(model, X_val, y_val, scoring="roc_auc", n_repeats=10, random_state=0)
ranking = pd.Series(imp.importances_mean, index=X_val.columns).sort_values(ascending=False)

def post_training_bias(y_true, y_pred, facet_mask_d):
    a, d = ~facet_mask_d, facet_mask_d
    q_a, q_d = y_pred[a].mean(), y_pred[d].mean()
    recall = lambda m: (y_pred[m & (y_true == 1)].mean() if (m & (y_true == 1)).any() else np.nan)
    acc = lambda m: (y_pred[m] == y_true[m]).mean()
    return {"DPPL": q_a - q_d, "DI": q_d / q_a if q_a else np.nan,
            "RD": recall(a) - recall(d), "AD": acc(a) - acc(d)}
```

Clarify explainability with SHAP (SageMaker SDK):

```python
from sagemaker import clarify
model_config = clarify.ModelConfig(model_name=model_name, instance_type="ml.m5.large",
                                   instance_count=1, accept_type="text/csv", content_type="text/csv")
shap_config = clarify.SHAPConfig(baseline=[baseline_row], num_samples=200, agg_method="mean_abs")
processor.run_explainability(data_config=data_config, model_config=model_config, explainability_config=shap_config)
processor.run_post_training_bias(data_config=data_config, data_bias_config=bias_config,
                                 model_config=model_config,
                                 model_predicted_label_config=clarify.ModelPredictedLabelConfig(probability_threshold=0.5),
                                 methods=["DPPL", "DI", "RD", "AD"])
```

Debugger rules on a training job:

```python
from sagemaker.debugger import Rule, rule_configs, ProfilerRule
rules = [Rule.sagemaker(rule_configs.loss_not_decreasing(), actions=rule_configs.ActionList(rule_configs.StopTraining())),
         Rule.sagemaker(rule_configs.overfit()),
         ProfilerRule.sagemaker(rule_configs.LowGPUUtilization())]
estimator = PyTorch(..., rules=rules)
```

## 7. AWS CLI implementation

```bash
# Debugger rule status for a job
aws sagemaker describe-training-job --training-job-name <job> \
  --query 'DebugRuleEvaluationStatuses[].{Rule:RuleConfigurationName,Status:RuleEvaluationStatus}'
# Clarify output report
aws s3 ls s3://<bucket>/clarify/ --recursive | grep -E 'analysis.json|report'
# Shadow tests (inference experiments)
aws sagemaker list-inference-experiments --type ShadowMode
aws sagemaker describe-inference-experiment --name <experiment>
```

## 8. Architecture diagram

```mermaid
flowchart LR
  M[Candidate model] --> CL[Clarify job]
  D[(Validation data)] --> CL
  CL --> SHAP[SHAP global + local]
  CL --> PTB[Post-training bias<br/>DPPL, DI, RD]
  SHAP & PTB --> REG[Model Registry metrics + model card]
  REG --> SHADOW[Shadow variant<br/>mirrored traffic]
  PROD[Production variant] --> USERS[Responses to users]
  SHADOW --> LOGS[(Captured responses)] --> CMP[Compare] --> PROMOTE{Promote?}
```

## 9. Practical engineering scenario

A hiring-screen model (resume → interview recommendation) must be audited.
Clarify reports DI = 0.72 for applicants over 50 (below the 0.8 four-fifths
guideline), and SHAP shows `years_since_graduation` as a top feature — a
proxy for age. The team removes the proxy, adds the relevant skill features,
retrains, and re-runs Clarify: DI = 0.91 with minor AUC loss. Results and
reasoning go into the model card; Model Monitor's bias drift monitor watches
DI in production.

## 10. Hands-on lab

`D2-L07-LAB` steps 5–6 compute permutation importance and post-training bias
(DPPL, DI, RD, AD) for the churn model across `age_group`, and write them into
`output/evaluation.json`. Compare with the pre-training metrics from
`D1-L06-LAB`.

## 11. Common mistakes

- Equating feature importance with causality.
- Removing the sensitive attribute and declaring fairness (proxies remain).
- SHAP with an unrepresentative baseline (attributions become misleading).
- Running long GPU training without Debugger/Profiler rules — wasting money on
  stalled jobs.
- Using A/B tests when risk requires no user exposure (use shadow tests).

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Clarify job slow/expensive | Kernel SHAP with many samples/rows | Reduce `num_samples`, sample rows, larger instance |
| Explanations unstable between runs | Few SHAP samples | Increase `num_samples`; fix seed |
| Debugger `LossNotDecreasing` triggers early | Rule thresholds too strict for warm-up | Adjust rule parameters (patience, steps) |
| Shadow variant errors | Payload/format mismatch | Check data capture logs; align serializer |

## 13. Certification examination questions

**Q1.** A lender must explain to each applicant which factors most influenced
their loan decision. Which capability should the ML engineer use?

A. SageMaker Clarify SHAP-based local explanations
B. SageMaker Debugger
C. Amazon CloudWatch
D. Global permutation importance only

<details><summary>Answer</summary>

**A.** Local SHAP values explain individual predictions. Debugger diagnoses
training; CloudWatch monitors; global importance (D) doesn't explain each
decision.
</details>

**Q2.** During training, the loss plateaus and gradients approach zero in
early layers. Which tool detects this automatically and can stop the job?

A. SageMaker Clarify
B. SageMaker Debugger built-in rules (VanishingGradient)
C. SageMaker Model Monitor
D. AWS X-Ray

<details><summary>Answer</summary>

**B.** Debugger rules analyse tensors during training and can trigger
StopTraining actions.
</details>

**Q3.** A team wants to evaluate a new model against live traffic without
exposing any customer to its predictions. What should they use?

A. A/B testing with 10% traffic
B. SageMaker shadow testing
C. Batch Transform on last month's data only
D. Blue/green deployment with all-at-once traffic shift

<details><summary>Answer</summary>

**B.** Shadow variants receive mirrored traffic but responses are not
returned to users. A/B and blue/green expose users.
</details>

## 14. Knowledge assessment

1. What do SHAP values for one prediction sum to?
2. What does DI = 0.6 mean?
3. Name two Debugger built-in rules and one Profiler rule.

<details><summary>Model answers</summary>

1. The model's prediction minus the baseline (expected) prediction.
2. The disadvantaged facet receives positive predictions at 60% of the rate
   of the advantaged facet — below the 0.8 guideline.
3. Debugger: VanishingGradient, Overfit, LossNotDecreasing, ExplodingTensor;
   Profiler: LowGPUUtilization, CPUBottleneck, IOBottleneck.
</details>

Interactive: `aws-ml-course quiz D2-L08`.

## 15. Key takeaways

- Clarify = pre/post-training bias + SHAP explainability (+ monitoring
  integration).
- Post-training metrics: DPPL, DI (four-fifths), RD, AD, TE, FT…
- Debugger rules catch training pathologies; Profiler finds resource
  bottlenecks.
- Shadow tests validate models on live traffic with zero user exposure.

## 16. Official documentation and references

- SageMaker Clarify: https://docs.aws.amazon.com/sagemaker/latest/dg/clarify-configure-processing-jobs.html
- Post-training bias metrics: https://docs.aws.amazon.com/sagemaker/latest/dg/clarify-measure-post-training-bias.html
- Feature attributions (SHAP): https://docs.aws.amazon.com/sagemaker/latest/dg/clarify-shapley-values.html
- SageMaker Debugger: https://docs.aws.amazon.com/sagemaker/latest/dg/train-debugger.html
- Debugger built-in rules: https://docs.aws.amazon.com/sagemaker/latest/dg/debugger-built-in-rules.html
- Shadow tests: https://docs.aws.amazon.com/sagemaker/latest/dg/shadow-tests.html
