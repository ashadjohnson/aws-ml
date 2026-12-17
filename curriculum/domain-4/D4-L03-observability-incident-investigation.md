# D4-L03 · Observability with CloudWatch, CloudTrail, and X-Ray; Incident Investigation

> **Domain 4 · Task 4.2 Monitor and optimize infrastructure and costs** · ~75 minutes · Related: `D4-L03-LAB`, Project P5
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

When an endpoint slows down at 02:00 or a training job fails after three
hours, you need evidence quickly: metrics to see *what* changed, logs to see
*why*, traces to see *where* time went, and an audit trail to see *who*
changed something. This lesson covers Amazon CloudWatch (metrics, alarms,
Logs, Logs Insights, Embedded Metric Format, dashboards, Synthetics),
AWS CloudTrail (management and data events), AWS X-Ray / CloudWatch
Application Signals for tracing, SageMaker-specific metrics and log
groups, SageMaker Debugger and Profiler for training, and a repeatable
incident investigation process.

## 2. Learning objectives

1. Locate SageMaker metrics (`AWS/SageMaker`, `/aws/sagemaker/Endpoints`,
   training job metrics) and log groups for jobs and endpoints.
2. Publish custom metrics with the Embedded Metric Format (EMF) and query
   logs with CloudWatch Logs Insights.
3. Create alarms (static, anomaly detection, composite) that page the right
   people without alert fatigue.
4. Use CloudTrail to answer "who changed or deleted this resource?" and
   know which events require data-event logging.
5. Apply a structured incident investigation: detect, scope, mitigate,
   diagnose, prevent.

## 3. Technical foundations

**SageMaker endpoint metrics (namespace `AWS/SageMaker`, dimensions
EndpointName, VariantName).**

| Metric | Meaning |
|---|---|
| `Invocations` | Requests to the variant |
| `Invocation4XXErrors` / `Invocation5XXErrors` | Client errors (bad payload) / model or container errors |
| `ModelLatency` | Time the container took (microseconds) |
| `OverheadLatency` | SageMaker overhead outside the container |
| `InvocationsPerInstance` | Used for autoscaling |
| `ModelSetupTime` | Serverless cold start time |

Instance metrics (CPU, memory, disk, GPU utilisation and GPU memory) are in
the `/aws/sagemaker/Endpoints` namespace; training jobs in
`/aws/sagemaker/TrainingJobs`. Container stdout/stderr goes to log groups
`/aws/sagemaker/Endpoints/<name>`, `/aws/sagemaker/TrainingJobs`,
`/aws/sagemaker/ProcessingJobs`, `/aws/sagemaker/TransformJobs`.

**Training job metrics** are extracted from logs with metric definitions
(regex such as `validation:auc=([0-9\.]+)`) and appear in CloudWatch.

**CloudTrail** records API calls. **Management events** (CreateEndpoint,
DeleteModel, PutBucketPolicy) are recorded by default for 90 days in Event
history; a **trail** stores them long-term in S3 and can send them to
CloudWatch Logs. **Data events** (S3 GetObject/PutObject, Lambda Invoke,
and some other high-volume operations) must be enabled explicitly and cost extra.
CloudTrail Lake allows SQL queries over events.

**X-Ray / Application Signals** trace requests across API Gateway, Lambda
and downstream calls, showing latency per segment.

## 4. Detailed explanations

### Embedded Metric Format

EMF lets a Lambda or container write a JSON log line that CloudWatch turns
into metrics automatically, avoiding `PutMetricData` calls in the request
path:

```json
{"_aws": {"Timestamp": 1765843200000, "CloudWatchMetrics": [{
   "Namespace": "MLA/Inference", "Dimensions": [["Model"]],
   "Metrics": [{"Name": "PredictionScore", "Unit": "None"}, {"Name": "FeatureNulls", "Unit": "Count"}]}]},
 "Model": "churn-v7", "PredictionScore": 0.82, "FeatureNulls": 0, "requestId": "abc"}
```

### Logs Insights queries

```
fields @timestamp, @message
| filter @message like /ERROR|Traceback/
| stats count() as errors by bin(5m)
| sort errors desc
```

```
filter ispresent(latency_ms)
| stats pct(latency_ms, 99) as p99, avg(latency_ms) as avg by model_version
```

### Alarms that work

- Alarm on symptoms users feel (p99 latency, 5xx rate), not on every cause.
- Use **anomaly detection** bands for metrics with daily cycles.
- **Composite alarms** combine conditions (`5xx high AND invocations > 100`)
  to reduce noise.
- Use `TreatMissingData` deliberately (missing invocations at night are
  normal; missing heartbeat metrics are not).
- Route severity: page for user impact, ticket for degradations.

### Training observability

**SageMaker Debugger** captures tensors and applies built-in rules
(vanishing gradients, overfitting, loss not decreasing) during training and
can stop the job. **Debugger profiler / SageMaker Profiler** show CPU/GPU
utilisation, I/O and data-loader bottlenecks, so you can fix
underutilised GPUs (for example by using Pipe/FastFile mode or more data
loader workers).

### Incident investigation process

1. **Detect** – alarm or user report; note start time.
2. **Scope** – which endpoint/variant, which metric, since when, all users
   or a segment? (dashboards, per-variant metrics)
3. **Mitigate** – roll back (previous endpoint config, shift variant
   weights), scale out, disable a feature flag. Restore service first.
4. **Diagnose** – correlate with changes: CloudTrail (`UpdateEndpoint`,
   `PutBucketPolicy`, IAM changes), deployment history, logs (stack
   traces), traces (slow downstream feature store), data monitor reports.
5. **Prevent** – post-incident review, new alarm or test, runbook update.

## 5. AWS service architecture

Endpoints, Lambda and Step Functions emit metrics and logs to CloudWatch.
A dashboard shows invocations, p50/p99 latency, 4xx/5xx, CPU/GPU and
Model Monitor violations per model. An organisation trail delivers
CloudTrail logs to a central, KMS-encrypted, Object Lock-protected bucket
and to CloudWatch Logs with metric filters for sensitive actions (deleting
endpoints, changing bucket policies). X-Ray traces the API Gateway →
Lambda → SageMaker path. Alarms go to SNS and incident tooling.

## 6. Python implementation

Emitting EMF from an inference Lambda without extra API calls:

```python
import json, time

def emf(namespace: str, dimensions: dict, metrics: dict, **props) -> str:
    return json.dumps({
        "_aws": {"Timestamp": int(time.time() * 1000), "CloudWatchMetrics": [{
            "Namespace": namespace, "Dimensions": [list(dimensions)],
            "Metrics": [{"Name": k, "Unit": "None"} for k in metrics]}]},
        **dimensions, **metrics, **props})

print(emf("MLA/Inference", {"Model": "churn-v7"}, {"PredictionScore": 0.82, "LatencyMs": 41.0},
          requestId="req-123"))
```

Who deleted the endpoint? (CloudTrail Event history, last 90 days):

```python
import boto3
ct = boto3.client("cloudtrail")
events = ct.lookup_events(LookupAttributes=[{"AttributeKey": "EventName", "AttributeValue": "DeleteEndpoint"}],
                          MaxResults=10)["Events"]
for e in events:
    print(e["EventTime"], e.get("Username"), [r["ResourceName"] for r in e.get("Resources", [])])
```

## 7. AWS CLI implementation

```bash
# p99 model latency over the last day, per hour
aws cloudwatch get-metric-statistics --namespace AWS/SageMaker --metric-name ModelLatency \
  --dimensions Name=EndpointName,Value=churn-prod Name=VariantName,Value=AllTraffic \
  --start-time $(date -u -d '-1 day' +%FT%TZ) --end-time $(date -u +%FT%TZ) \
  --period 3600 --extended-statistics p99

# Logs Insights query on endpoint logs
aws logs start-query --log-group-name /aws/sagemaker/Endpoints/churn-prod \
  --start-time $(date -d '-1 hour' +%s) --end-time $(date +%s) \
  --query-string 'filter @message like /Traceback/ | stats count() by bin(5m)'
aws logs get-query-results --query-id <id>

# Composite alarm
aws cloudwatch put-composite-alarm --alarm-name churn-prod-user-impact \
  --alarm-rule 'ALARM("churn-prod-5xx") AND ALARM("churn-prod-has-traffic")' \
  --alarm-actions <sns-arn>

# Audit
aws cloudtrail lookup-events --lookup-attributes AttributeKey=EventName,AttributeValue=UpdateEndpoint --max-results 5
```

## 8. Architecture diagram

```mermaid
flowchart LR
  EP[SageMaker endpoint] --> M[CloudWatch metrics]
  EP --> L[CloudWatch Logs]
  Lam[Lambda with EMF] --> L --> M
  APIGW[API Gateway] --> XR[X-Ray traces]
  Lam --> XR
  API[All API calls] --> CT[CloudTrail trail -> S3 + Logs]
  M --> A{Alarms / composite / anomaly}
  A --> SNS[SNS -> on-call]
  L --> LI[Logs Insights investigations]
  CT --> LI
```

## 9. Practical engineering scenario

At 02:10 the 5xx alarm on the fraud endpoint fires. Scope: only the
`AllTraffic` variant, starting 01:55; `ModelLatency` normal, `OverheadLatency`
normal, errors 30%. Logs Insights shows `KeyError: 'merchant_category'`
tracebacks. CloudTrail shows no endpoint changes, but the upstream payment
service deployed at 01:50 and renamed a field. Mitigation: the API gateway
mapping template restores the old field name; errors drop to zero by 02:25.
Prevention: the inference handler now validates the schema and returns a
clear 4xx error, a data-quality monitor checks completeness hourly, and a
contract test runs in the payment service's CI.

## 10. Hands-on lab

`aws-ml-course lab D4-L03-LAB`:

1. Runs a local "inference service" simulation that writes EMF log lines
   (with latency, prediction, model version) including an injected
   incident: a schema change that causes errors and a latency regression.
2. Parses the EMF logs into metrics and computes p50/p99, error rate per
   5-minute bin.
3. Implements a mini "Logs Insights" filter/stats query in Python to
   locate the first error and the most common traceback.
4. Evaluates alarm rules (static, composite) against the series and writes
   `output/incident_report.json` with timeline and root cause.
5. Optional AWS step: creates a CloudWatch dashboard and alarm for one of
   your endpoints after confirmation; cleanup deletes them.

## 11. Common mistakes

- Looking only at averages; latency problems live in p95/p99.
- Confusing `ModelLatency` (container) with `OverheadLatency` (SageMaker).
- Expecting S3 object-level reads in CloudTrail without enabling data events.
- Alarms on every metric, causing alert fatigue and ignored pages.
- Logging full request payloads with PII to CloudWatch Logs.
- Not setting log retention, so logs are kept (and billed) forever.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| High `ModelLatency` | Model/compute bound, cold model load, slow downstream call | Profile handler, larger instance, autoscaling, cache |
| High `OverheadLatency` | Large payloads, network | Reduce payload, compress, use async for big inputs |
| Many 4XX | Bad content type or schema from callers | Validate and document contract; check client changes |
| Many 5XX | Exceptions in container, OOM | Check endpoint log group; memory metrics; fix handler |
| No logs from training | Role lacks `logs:CreateLogStream`/`PutLogEvents` or job failed before start | Fix role; check `FailureReason` |
| Can't find who changed a policy | Event older than 90 days without trail | Create an organisation trail to S3 |

## 13. Certification examination questions

**Q1.** An endpoint's p99 latency doubled. `OverheadLatency` is unchanged and
`ModelLatency` doubled. Where should the engineer look FIRST?

A. Network configuration of the client
B. The inference container: model code, instance resources, downstream calls
C. CloudTrail management events
D. S3 bucket policies

<details><summary>Answer</summary>

**B.** `ModelLatency` is time inside the container; the increase is in model
execution or its dependencies.
</details>

**Q2.** A security team must identify which IAM principal deleted a
SageMaker model three weeks ago. Which service provides this?

A. CloudWatch metrics
B. AWS CloudTrail
C. AWS X-Ray
D. SageMaker Model Monitor

<details><summary>Answer</summary>

**B.** CloudTrail records management API calls including the caller identity;
Event history covers 90 days.
</details>

**Q3.** A Lambda function must publish custom per-request model metrics with
the LEAST latency impact and code. What should it use?

A. `PutMetricData` on every request
B. CloudWatch Embedded Metric Format log lines
C. Writing CSV files to S3
D. CloudTrail data events

<details><summary>Answer</summary>

**B.** EMF turns structured log lines into metrics asynchronously.
</details>

## 14. Knowledge assessment

1. Which log group contains an endpoint's container output?
2. What is the difference between management and data events in CloudTrail?
3. List the five steps of the incident process in order.

<details><summary>Model answers</summary>

1. `/aws/sagemaker/Endpoints/<endpoint-name>`.
2. Management events are control-plane operations (create/update/delete),
   logged by default; data events are high-volume resource operations
   (S3 object reads/writes, Lambda invokes) that must be enabled and cost extra.
3. Detect, scope, mitigate, diagnose, prevent.
</details>

Interactive: `aws-ml-course quiz D4-L03`.

## 15. Key takeaways

- Metrics show what, logs show why, traces show where, CloudTrail shows who.
- Know SageMaker metrics: Invocations, 4XX/5XX, ModelLatency vs
  OverheadLatency, InvocationsPerInstance, ModelSetupTime.
- EMF for cheap custom metrics; Logs Insights for investigation.
- Composite and anomaly-detection alarms reduce noise.
- Mitigate first, then diagnose and prevent.

## 16. Official documentation and references

- SageMaker metrics in CloudWatch: https://docs.aws.amazon.com/sagemaker/latest/dg/monitoring-cloudwatch.html
- SageMaker logs in CloudWatch: https://docs.aws.amazon.com/sagemaker/latest/dg/logging-cloudwatch.html
- Logging SageMaker API calls with CloudTrail: https://docs.aws.amazon.com/sagemaker/latest/dg/logging-using-cloudtrail.html
- Embedded Metric Format: https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/CloudWatch_Embedded_Metric_Format_Specification.html
- Logs Insights query syntax: https://docs.aws.amazon.com/AmazonCloudWatch/latest/logs/CWL_QuerySyntax.html
- Composite alarms: https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/Create_Composite_Alarm.html
- CloudTrail data events: https://docs.aws.amazon.com/awscloudtrail/latest/userguide/logging-data-events-with-cloudtrail.html
- SageMaker Debugger: https://docs.aws.amazon.com/sagemaker/latest/dg/train-debugger.html
