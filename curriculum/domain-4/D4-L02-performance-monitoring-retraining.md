# D4-L02 · Model Performance Monitoring, A/B Testing, and Retraining Triggers

> **Domain 4 · Task 4.1 Monitor model inference (with Task 3.3)** · ~60 minutes · Related: `D3-L06-LAB`, `D4-L01-LAB`, Project P5
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

Drift tells you inputs changed; it does not tell you whether the business
outcome got worse. This lesson covers monitoring what matters: online and
offline model metrics, business KPIs, latency and error budgets, and
comparison of model versions in production using **production variants**
(A/B testing), shadow tests and multi-armed bandit ideas. It ends with
designing **retraining triggers** and a closed feedback loop (human review
with Amazon Augmented AI where appropriate).

## 2. Learning objectives

1. Define technical, model and business metrics for a deployed model and
   where each is measured.
2. Run an A/B test with SageMaker production variants (weights and target
   variant routing) and evaluate it statistically.
3. Explain when to use shadow testing, A/B testing, canary and
   interleaving/bandits.
4. Design retraining triggers (schedule, data volume, drift, performance) and
   guard them against loops and regressions.
5. Use Amazon A2I to route low-confidence predictions to humans and feed
   labels back into training.

## 3. Technical foundations

**Three layers of metrics.**

| Layer | Examples | Source |
|---|---|---|
| Operational | `ModelLatency`, `OverheadLatency`, `Invocations`, `Invocation4XXErrors`, `Invocation5XXErrors`, CPU/GPU/memory utilisation | CloudWatch `AWS/SageMaker` |
| Model | AUC, precision@k, RMSE, calibration, prediction distribution | Model Monitor model quality, custom jobs |
| Business | Churn saved, fraud losses, conversion, revenue per session | Application analytics, data warehouse |

**Production variants.** One endpoint can host several variants, each with
its own model and instance fleet. Traffic splits by **variant weight**
(for example 90/10), or a caller sets `TargetVariant` to force a variant.
CloudWatch metrics are per variant, so latency and errors compare directly.
You adjust weights with `UpdateEndpointWeightsAndCapacities` without
redeploying.

**A/B test statistics.** For conversion-type metrics, a two-proportion
z-test compares rates; decide the minimum detectable effect and sample size
*before* starting. Stopping early when the result "looks good" inflates
false positives.

## 4. Detailed explanations

### Comparing model versions

| Method | Users see new model? | Measures | Use when |
|---|---|---|---|
| Offline evaluation | No | Metrics on held-out data | Always first |
| Shadow test | No | Latency, prediction differences | Risky changes, no user impact allowed |
| Canary (guardrails) | Small % | Operational health | Safe rollout |
| A/B test (variants) | Split | Business outcome | Need causal evidence of improvement |
| Multi-armed bandit | Adaptive split | Maximise reward during test | Many variants, short-lived content |

### Retraining triggers

1. **Scheduled** (weekly/monthly) – predictable; may waste compute or be too
   slow when change is sudden.
2. **Data-volume** – when N new labelled examples are available.
3. **Drift-based** – Model Monitor violation alarms (D4-L01).
4. **Performance-based** – model quality metric below threshold for k
   consecutive windows.

Guardrails for automatic retraining:

- Cooldown period and maximum retrains per week.
- Require enough new data; avoid retraining on the very window containing a
  data bug.
- Champion/challenger evaluation on a recent holdout and on a stable
  reference set (to avoid catastrophic forgetting).
- Same approval and guarded deployment as any release (D3-L08).

### Feedback loops and human review

**Amazon Augmented AI (A2I)** creates human review workflows: when a
prediction's confidence is below a threshold (or random sample for audit),
A2I creates a human loop with a worker task template; reviewers can be a
private workforce, vendors or Mechanical Turk. Reviewed labels land in S3
and become ground truth for model-quality monitoring and retraining.

Beware **feedback loops** where the model influences its own future
training data (a recommender only gets clicks on items it showed). Keep an
exploration slice or randomized holdout to obtain unbiased labels.

## 5. AWS service architecture

An endpoint hosts `champion` (90%) and `challenger` (10%) variants.
Requests include an `InferenceId`; the application logs the variant
returned in the response (`InvokedProductionVariant`) with the outcome. A
daily Athena query joins predictions with outcomes per variant; a Lambda
computes the z-test and publishes custom CloudWatch metrics. Low-confidence
predictions go to an A2I human loop. A CloudWatch composite alarm (model
quality below threshold AND sufficient new labels) triggers EventBridge →
SageMaker Pipeline retraining, which registers a challenger for approval.

## 6. Python implementation

```python
import math

def two_proportion_z(conv_a, n_a, conv_b, n_b):
    p_a, p_b = conv_a / n_a, conv_b / n_b
    p = (conv_a + conv_b) / (n_a + n_b)
    se = math.sqrt(p * (1 - p) * (1 / n_a + 1 / n_b))
    z = (p_b - p_a) / se
    p_value = math.erfc(abs(z) / math.sqrt(2))      # two-sided
    return {"lift": p_b - p_a, "z": round(z, 3), "p_value": round(p_value, 4)}

print(two_proportion_z(conv_a=1180, n_a=20000, conv_b=1310, n_b=20000))

def should_retrain(window_metrics, threshold=0.75, consecutive=3, new_labels=0, min_labels=5000,
                   hours_since_last=999, cooldown_h=72):
    below = all(m < threshold for m in window_metrics[-consecutive:])
    return below and new_labels >= min_labels and hours_since_last >= cooldown_h
```

Adjusting variant weights after the test (boto3, changes a live endpoint):

```python
import boto3
boto3.client("sagemaker").update_endpoint_weights_and_capacities(
    EndpointName="churn-prod",
    DesiredWeightsAndCapacities=[{"VariantName": "champion", "DesiredWeight": 0.0},
                                 {"VariantName": "challenger", "DesiredWeight": 1.0}])
```

## 7. AWS CLI implementation

```bash
# Force a request to a specific variant (useful for testing)
aws sagemaker-runtime invoke-endpoint --endpoint-name churn-prod --target-variant challenger \
  --content-type text/csv --body fileb://row.csv out.json

# Per-variant latency
aws cloudwatch get-metric-statistics --namespace AWS/SageMaker --metric-name ModelLatency \
  --dimensions Name=EndpointName,Value=churn-prod Name=VariantName,Value=challenger \
  --start-time 2026-12-15T00:00:00Z --end-time 2026-12-16T00:00:00Z --period 3600 \
  --extended-statistics p99

# Shift traffic
aws sagemaker update-endpoint-weights-and-capacities --endpoint-name churn-prod \
  --desired-weights-and-capacities VariantName=champion,DesiredWeight=0.5 VariantName=challenger,DesiredWeight=0.5

# Human review loops
aws sagemaker list-flow-definitions
aws sagemaker-a2i-runtime list-human-loops --flow-definition-arn <arn> --creation-time-after 2026-12-01
```

## 8. Architecture diagram

```mermaid
flowchart LR
  App --> EP{Endpoint}
  EP -- 90% --> V1[champion variant]
  EP -- 10% --> V2[challenger variant]
  V1 --> Log[(Predictions + variant + InferenceId)]
  V2 --> Log
  Out[(Business outcomes)] --> Ath[Athena join per variant]
  Log --> Ath --> Stats[Lambda: z-test -> CloudWatch]
  EP -- low confidence --> A2I[A2I human review] --> GT[(Ground truth S3)]
  GT --> MQ[Model quality monitor] --> Al{Alarm + enough labels}
  Al --> RT[Retraining pipeline -> registry]
```

## 9. Practical engineering scenario

A retailer's new ranking model improved offline NDCG by 4%, but the team
must prove revenue impact. The engineer deploys it as a challenger variant
with 10% weight, computes the sample size needed to detect a 0.5-point
conversion lift (about 20,000 sessions per arm), and lets the test run a
full week to cover weekday effects. Per-variant CloudWatch metrics confirm
latency parity. The z-test shows a lift with p = 0.007, so weights are
shifted to 100% challenger with `UpdateEndpointWeightsAndCapacities`, and
the old variant is removed in the next endpoint config.

## 10. Hands-on lab

Use `aws-ml-course lab D4-L01-LAB` for drift-based triggers and
`aws-ml-course lab D3-L06-LAB` for champion/challenger registration. Project
P5 (`aws-ml-course project P5`) combines them: a simulated monthly loop
computes performance per window, decides whether to retrain with the
guardrails above, and records every decision.

## 11. Common mistakes

- Declaring an A/B winner before reaching the planned sample size.
- Comparing variants on different time periods or user segments.
- Retraining on a schedule while ignoring that labels are delayed.
- Automatic retrain-and-deploy loops without champion/challenger checks.
- Monitoring only latency and errors, not model or business metrics.
- Feedback loops that only collect labels for items the model chose.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Variant traffic split not matching weights | Small sample, or clients use `TargetVariant` | Check request counts per variant over a longer window |
| A/B shows no difference | Underpowered test | Compute sample size; run longer or increase challenger share |
| Retraining runs daily | Alarm stays in ALARM; no cooldown | Add cooldown, require new labels, reset after deployment |
| Human loops not created | Activation conditions never met or role lacks permissions | Check flow definition conditions and IAM |
| Model quality metrics missing | Ground truth uploaded without matching `inference_id` | Fix join keys |

## 13. Certification examination questions

**Q1.** A company wants to measure whether a new model increases conversions
compared with the current model on live traffic, sending 20% of requests to
the new model. What should the engineer configure?

A. Two production variants on one endpoint with weights 0.8 and 0.2
B. A shadow variant
C. Batch transform on yesterday's data
D. A multi-model endpoint

<details><summary>Answer</summary>

**A.** Weighted production variants implement an A/B test with per-variant
metrics. A shadow variant's responses are not returned, so it cannot
measure conversions.
</details>

**Q2.** Predictions with confidence below 0.6 must be reviewed by staff
before being acted on, and the reviewed labels used for retraining. Which
service fits?

A. Amazon Comprehend
B. Amazon Augmented AI (A2I)
C. SageMaker Debugger
D. Amazon Inspector

<details><summary>Answer</summary>

**B.** A2I creates human review loops based on conditions such as confidence.
</details>

**Q3.** An automated retraining job triggered by drift alarms runs every few
hours and sometimes deploys worse models. What should be added? (Choose TWO.)

A. A cooldown and a minimum amount of new labelled data before retraining
B. A champion/challenger evaluation and approval before deployment
C. Higher sampling percentage for data capture
D. Disable CloudWatch alarms
E. A larger training instance

<details><summary>Answer</summary>

**A, B.** Cooldown/data requirements stop loops; champion/challenger gates
stop regressions.
</details>

## 14. Knowledge assessment

1. Name one operational, one model and one business metric for a churn model.
2. Why is shadow testing not suitable for measuring business impact?
3. Describe a feedback loop problem and one mitigation.

<details><summary>Model answers</summary>

1. Operational: p99 `ModelLatency`; model: precision@top-10%; business:
   retained revenue from contacted customers.
2. Shadow responses are never shown to users, so user behaviour cannot
   change in response to them.
3. A recommender trained only on clicks for items it showed reinforces its
   own choices; keep a random exploration slice or holdout for unbiased labels.
</details>

Interactive: `aws-ml-course quiz D4-L02`.

## 15. Key takeaways

- Monitor operational, model and business metrics.
- Production variants with weights (or `TargetVariant`) for A/B tests; plan
  sample size and use proper statistics.
- Shadow for safety, canary for rollout, A/B for causal impact.
- Retraining triggers need cooldowns, data minimums, champion/challenger and
  approval.
- A2I adds human review and produces ground truth.

## 16. Official documentation and references

- Production variants / A/B testing: https://docs.aws.amazon.com/sagemaker/latest/dg/model-ab-testing.html
- SageMaker CloudWatch metrics: https://docs.aws.amazon.com/sagemaker/latest/dg/monitoring-cloudwatch.html
- Shadow tests: https://docs.aws.amazon.com/sagemaker/latest/dg/shadow-tests.html
- Model quality monitoring and ground truth: https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-model-quality-merge.html
- Amazon Augmented AI: https://docs.aws.amazon.com/sagemaker/latest/dg/a2i-use-augmented-ai-a2i-human-review-loops.html
- MLOps automation with SageMaker: https://docs.aws.amazon.com/sagemaker/latest/dg/mlops.html
