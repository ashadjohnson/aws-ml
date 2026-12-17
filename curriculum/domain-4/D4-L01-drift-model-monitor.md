# D4-L01 · Data Drift, Concept Drift, and SageMaker Model Monitor

> **Domain 4 · Task 4.1 Monitor model inference** · ~75 minutes · Related: `D4-L01-LAB`, Project P5
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

A model that scored well at deployment silently decays as the world
changes: customer behaviour shifts, upstream systems change units, a new
product line appears. Monitoring catches this before business metrics
suffer. This lesson defines the types of drift, the statistics used to
detect them (PSI, KS test, KL/JS divergence, chi-square), and **Amazon
SageMaker Model Monitor**'s four monitor types: data quality, model
quality, bias drift and feature attribution drift. You will learn how data
capture, baselines, constraints, monitoring schedules and CloudWatch
alarms fit together.

## 2. Learning objectives

1. Distinguish data (covariate) drift, prior (label) drift, and concept
   drift, plus training-serving skew.
2. Compute and interpret PSI and the two-sample KS statistic.
3. Configure endpoint data capture and create a baseline (statistics and
   constraints) from training data.
4. Choose the right Model Monitor type (data quality, model quality, bias
   drift, feature attribution drift) for a scenario.
5. Route violations to CloudWatch metrics, alarms and retraining workflows.

## 3. Technical foundations

**Types of change.**

| Type | What changes | Example | Detect with |
|---|---|---|---|
| Data (covariate) drift | P(X) | New customers are younger | Input feature statistics vs baseline |
| Prior / label drift | P(y) | Fraud rate doubles | Prediction distribution, ground truth |
| Concept drift | P(y \| X) | Same features, behaviour now means something else | Model quality with ground-truth labels |
| Training-serving skew | Features computed differently online | Training used monthly fee in dollars, endpoint gets cents | Data quality monitor from day one |

**Population Stability Index (PSI).** Bin the baseline feature into
buckets (deciles), compute the proportion in each bucket for baseline
(`b_i`) and current (`c_i`) data:

```
PSI = Σ (c_i − b_i) · ln(c_i / b_i)
```

Rule of thumb: < 0.1 no significant change, 0.1–0.25 moderate, > 0.25
significant drift.

**Kolmogorov–Smirnov (KS).** The maximum distance between two empirical
CDFs; with a p-value from the two-sample test. Sensitive with large samples,
so combine statistical significance with an effect-size threshold.

**Categorical drift.** Chi-square test or L-infinity distance between
category frequency vectors; new unseen categories are a violation in
themselves.

**JS divergence** is a symmetric, bounded version of KL divergence and is
used by SageMaker Clarify for distribution comparisons.

## 4. Detailed explanations

### Model Monitor building blocks

1. **Data capture** on the endpoint config (`DataCaptureConfig`): sample a
   percentage of requests and/or responses to S3 as JSON Lines. Batch
   transform jobs also support data capture.
2. **Baseline job**: runs on the training dataset and writes
   `statistics.json` (per-feature distributions, completeness) and
   `constraints.json` (inferred rules: type, completeness, non-negativity,
   categorical domain, distribution distance threshold).
3. **Monitoring schedule**: hourly or daily processing job compares
   captured data with the baseline and writes a `constraint_violations.json`
   report.
4. **CloudWatch**: with `enable_cloudwatch_metrics`, per-feature metrics
   and violation counts are emitted; alarms trigger SNS/EventBridge actions.

### The four monitor types

| Monitor | Needs | Answers |
|---|---|---|
| Data quality | Captured inputs + baseline from training data | Are inputs missing, mistyped, out of range or drifted? |
| Model quality | Captured predictions + **ground-truth labels** merged by `inference_id` | Has accuracy/F1/RMSE dropped? (detects concept drift) |
| Bias drift (Clarify) | Predictions, facet column, optional labels | Have bias metrics such as DPPL changed beyond thresholds? |
| Feature attribution drift (Clarify) | SHAP baseline | Has feature importance ranking changed (NDCG)? |

Ground truth often arrives late (chargebacks after 60 days). Model quality
monitoring then lags; data quality and prediction-distribution monitoring
are early warning signals.

### Choosing thresholds and windows

- Too-sensitive thresholds create alarm fatigue; set them using historical
  variation (replay several weeks of data against the baseline).
- Seasonal features (holiday traffic) drift every year; consider a seasonal
  baseline or wider thresholds.
- Monitor the features with the highest importance first.

### Responding to drift

1. Investigate: which features, since when, which upstream change?
2. Data bug (skew) → fix the pipeline, not the model.
3. Real population change → retrain with recent data (D4-L02), possibly
   with time-weighted samples, then champion/challenger promotion.
4. Concept change → may need new features or labels, not just retraining.

## 5. AWS service architecture

The endpoint captures 20% of requests and responses to
`s3://bucket/datacapture/`. A baseline job on the training data writes
statistics and constraints. An hourly data-quality schedule and a daily
model-quality schedule (with ground truth from a labelling process written
to S3) produce reports in S3 and metrics in CloudWatch. A CloudWatch alarm
on violations sends an event to EventBridge, which starts the retraining
Step Functions workflow and notifies the team via SNS. SageMaker Studio
shows monitoring history per endpoint.

## 6. Python implementation

Drift statistics from scratch (the lab implements these and tests them):

```python
import numpy as np
from scipy import stats   # optional; the lab provides a NumPy KS implementation

def psi(baseline, current, bins=10, eps=1e-6):
    edges = np.unique(np.quantile(baseline, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    b = np.histogram(baseline, edges)[0] / len(baseline) + eps
    c = np.histogram(current, edges)[0] / len(current) + eps
    return float(np.sum((c - b) * np.log(c / b)))

rng = np.random.default_rng(0)
train_usage = rng.gamma(2.0, 10.0, 5000)
same = rng.gamma(2.0, 10.0, 2000)
shifted = rng.gamma(2.0, 14.0, 2000)          # heavier usage after a product launch
print(round(psi(train_usage, same), 3), round(psi(train_usage, shifted), 3))
print(stats.ks_2samp(train_usage, shifted).statistic)
```

Configuring Model Monitor with the SageMaker Python SDK (billable):

```python
from sagemaker.model_monitor import DefaultModelMonitor, DataCaptureConfig, CronExpressionGenerator
from sagemaker.model_monitor.dataset_format import DatasetFormat

capture = DataCaptureConfig(enable_capture=True, sampling_percentage=20,
                            destination_s3_uri="s3://<bucket>/datacapture")
# predictor = model.deploy(..., data_capture_config=capture)

monitor = DefaultModelMonitor(role="<role>", instance_count=1, instance_type="ml.m5.xlarge",
                              volume_size_in_gb=20, max_runtime_in_seconds=3600)
monitor.suggest_baseline(baseline_dataset="s3://<bucket>/train/train_with_header.csv",
                         dataset_format=DatasetFormat.csv(header=True),
                         output_s3_uri="s3://<bucket>/monitor/baseline")
monitor.create_monitoring_schedule(endpoint_input="churn-prod",
    output_s3_uri="s3://<bucket>/monitor/reports",
    statistics=monitor.baseline_statistics(), constraints=monitor.suggested_constraints(),
    schedule_cron_expression=CronExpressionGenerator.hourly(), enable_cloudwatch_metrics=True)
```

## 7. AWS CLI implementation

```bash
aws sagemaker list-monitoring-schedules --endpoint-name churn-prod
aws sagemaker describe-monitoring-schedule --monitoring-schedule-name churn-dq \
  --query 'LastMonitoringExecutionSummary'
aws sagemaker list-monitoring-executions --monitoring-schedule-name churn-dq \
  --sort-by ScheduledTime --sort-order Descending --max-results 5
aws s3 cp s3://<bucket>/monitor/reports/<path>/constraint_violations.json -

# Alarm on a feature drift metric emitted by Model Monitor
aws cloudwatch put-metric-alarm --alarm-name churn-usage-drift \
  --namespace aws/sagemaker/Endpoints/data-metrics --metric-name feature_baseline_drift_usage_hours \
  --dimensions Name=Endpoint,Value=churn-prod Name=MonitoringSchedule,Value=churn-dq \
  --statistic Maximum --period 3600 --evaluation-periods 1 --threshold 0.1 \
  --comparison-operator GreaterThanThreshold --alarm-actions <sns-topic-arn>

# Pause monitoring (stops scheduled processing charges)
aws sagemaker stop-monitoring-schedule --monitoring-schedule-name churn-dq
```

## 8. Architecture diagram

```mermaid
flowchart LR
  Client --> EP[Endpoint with data capture]
  EP --> Cap[(S3 datacapture/)]
  Train[(Training data)] --> BL[Baseline job: statistics + constraints]
  Cap --> MS[Monitoring schedule hourly]
  BL --> MS
  GT[(Ground truth labels)] --> MQ[Model quality schedule]
  Cap --> MQ
  MS --> Rep[(Violation reports)]
  MS --> CW[CloudWatch metrics]
  MQ --> CW
  CW --> Al{Alarm}
  Al --> EB[EventBridge -> retraining workflow]
  Al --> SNS[SNS on-call]
```

## 9. Practical engineering scenario

A churn model's precision fell from 0.71 to 0.52 over six weeks, but nobody
noticed until the retention team complained. Investigation showed that
after a mobile-app release, `usage_hours` was reported in minutes for iOS
users (training-serving skew), and a new "family" plan appeared that the
model had never seen. The engineer enables data capture, creates a
data-quality baseline (which flags the unseen category and the range
violation immediately), adds a model-quality monitor with labels that
arrive after 30 days, and alarms on PSI > 0.2 for the top five features.
The unit bug is fixed upstream, and the model is retrained with the new
plan.

## 10. Hands-on lab

`aws-ml-course lab D4-L01-LAB`:

1. Generates baseline churn data and two "production" windows: one stable,
   one with drift (`make_churn(drift=True)`), including a unit bug.
2. Implements PSI, two-sample KS and categorical checks; writes
   `output/statistics.json` and `output/constraints.json` in a format modelled on
   Model Monitor's.
3. Produces `output/constraint_violations.json` for each window and a drift
   report table ranked by severity.
4. Optional AWS step (confirmation required): prints the Model Monitor
   baseline/schedule configuration for your endpoint; cleanup stops and
   deletes schedules it created.

## 11. Common mistakes

- Treating data drift as proof that accuracy dropped (it is a warning,
  not a measurement of quality).
- Expecting model quality monitoring to work without ground-truth labels.
- Building the baseline from a different dataset than the one used to train.
- Capturing 100% of high-volume traffic and paying for storage and
  processing that adds no signal.
- Using p-values alone with huge samples (everything is "significant").
- Forgetting that captured data may contain PII: encrypt with KMS and limit
  access.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Monitoring execution `Failed` "no data" | Data capture disabled or no traffic in the window | Check `DataCaptureConfig` and S3 prefix |
| Every feature flagged | Baseline columns misaligned with captured CSV (header/order) | Match column order; use headers in baseline dataset |
| Model quality job fails | Ground truth not merged (missing `inference_id`) | Pass `InferenceId` on invoke; write labels with matching IDs |
| No CloudWatch metrics | `enable_cloudwatch_metrics` false | Enable on the schedule |
| Too many alarms | Thresholds too tight / seasonal | Replay history to calibrate; use seasonal baselines |

## 13. Certification examination questions

**Q1.** A fraud model's input distributions are unchanged, but precision has
dropped steadily since fraudsters changed tactics. What type of change is
this, and which monitor detects it?

A. Data drift; data quality monitor
B. Concept drift; model quality monitor with ground-truth labels
C. Training-serving skew; feature attribution monitor
D. Label leakage; bias drift monitor

<details><summary>Answer</summary>

**B.** P(y|X) changed while P(X) did not; only comparing predictions with
labels reveals it.
</details>

**Q2.** An engineer must detect when the statistical properties of
endpoint inputs deviate from the training data with the LEAST custom code.
What should they do?

A. Write a Lambda function that computes histograms
B. Enable data capture and schedule a SageMaker Model Monitor data quality job with a baseline created from the training dataset
C. Enable CloudTrail data events
D. Use SageMaker Debugger

<details><summary>Answer</summary>

**B.** Model Monitor's data quality monitor compares captured inputs with a
baseline and emits violations and metrics.
</details>

**Q3.** A bank must be alerted if the relative importance of features used by
its credit model changes significantly. Which monitor should it use?

A. Data quality
B. Model quality
C. Feature attribution drift (SageMaker Clarify)
D. Bias drift

<details><summary>Answer</summary>

**C.** Feature attribution drift compares SHAP-based attributions with a
baseline.
</details>

## 14. Knowledge assessment

1. Compute the PSI contribution of a bin with baseline share 0.10 and current
   share 0.20.
2. What two artifacts does a Model Monitor baseline job produce?
3. Why can model quality monitoring lag behind data quality monitoring?

<details><summary>Model answers</summary>

1. (0.20 − 0.10) × ln(0.20 / 0.10) = 0.10 × 0.693 ≈ 0.069.
2. `statistics.json` and `constraints.json`.
3. It needs ground-truth labels, which often arrive days or weeks after the
   prediction.
</details>

Interactive: `aws-ml-course quiz D4-L01`.

## 15. Key takeaways

- Data drift (P(X)), label drift (P(y)), concept drift (P(y|X)) and
  training-serving skew need different detectors.
- PSI < 0.1 stable, 0.1–0.25 moderate, > 0.25 significant.
- Model Monitor: data capture → baseline → schedule → violations → CloudWatch.
- Four monitor types: data quality, model quality, bias drift, feature
  attribution drift.

## 16. Official documentation and references

- SageMaker Model Monitor: https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor.html
- Data capture: https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-data-capture.html
- Data quality monitoring: https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-data-quality.html
- Model quality monitoring: https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-model-quality.html
- Bias drift: https://docs.aws.amazon.com/sagemaker/latest/dg/clarify-model-monitor-bias-drift.html
- Feature attribution drift: https://docs.aws.amazon.com/sagemaker/latest/dg/clarify-model-monitor-feature-attribution-drift.html
- CloudWatch metrics for Model Monitor: https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-interpreting-cloudwatch.html
