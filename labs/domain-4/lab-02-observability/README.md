# D4-L03-LAB · Investigate an inference incident with EMF logs, Logs Insights-style queries and CloudWatch alarms

When an endpoint misbehaves you have three sources of truth: metrics (CloudWatch, including SageMaker's ModelLatency and Invocation5XXErrors), logs (CloudWatch Logs, searched with Logs Insights) and traces. This lab gives you three hours of logs from an inference service in which a deployment goes wrong, and walks the same investigation you would do in the console: metrics show *when*, queries show *what*, alarms show *whether you would have been paged*.

## Objectives

- Emit Embedded Metric Format (EMF) logs that become CloudWatch metrics without extra API calls
- Compute p50/p99 latency and error rate per 5-minute period from raw logs
- Use filter/stats/sort queries (CloudWatch Logs Insights syntax) to isolate the root cause
- Evaluate static, M-out-of-N and composite alarms and see why composite alarms reduce noisy pages
- Write an incident report with a timeline, root cause and remediation
- Optionally create a CloudWatch dashboard and alarms for one of your endpoints

## Prerequisites

- Lesson D4-L03 (and D4-L01)
- Optional AWS step: a SageMaker endpoint of your own (for example from D3-L01-LAB)

## Packages

`numpy`, `boto3 (optional AWS step)`

## AWS permissions (optional AWS steps only)

- cloudwatch:PutDashboard, cloudwatch:DeleteDashboards, cloudwatch:PutMetricAlarm, cloudwatch:PutCompositeAlarm, cloudwatch:DeleteAlarms

## Files

| File | Purpose |
|---|---|
| `src/service_sim.py` | Writes ~5,400 EMF log lines; v8 is deployed at +95 min alongside a client sending monthly_fee as '$39.00'; background feature-store timeouts add noise |
| `src/logs.py` | Reads the EMF file into records with @timestamp |
| `src/metrics.py` | 5-minute request count, p50, p99 and error rate (what CloudWatch extracts from EMF) |
| `src/insights.py` | Mini Logs Insights engine (fields, filter, stats count/avg/pct by, sort, limit) and the five investigation queries |
| `src/alarms.py` | M-of-N static alarms, a noisy zero-threshold alarm and a composite alarm; writes output/incident_report.json |
| `src/cloudwatch_aws.py` | [AWS, billable] dashboard + ModelLatency p99 and 5XX alarms + composite alarm for your endpoint; `--delete` |
| `validate.py` | Checks the regression is visible, the root cause is isolated and the composite alarm paged once |

## Configuration

Alarm thresholds live in `ALARMS` in src/alarms.py. For the AWS step set `MLA_ENDPOINT_NAME` (and `MLA_VARIANT_NAME` if not AllTraffic). Try your own queries: `uv run python src/insights.py "filter Error = 1 | stats count(*) by ModelVersion"`.

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Simulate 3 hours of inference traffic with an incident (EMF logs) | `python src/service_sim.py` | local |
| 2 | Extract 5-minute metrics (p50, p99, error rate) | `python src/metrics.py` | local |
| 3 | Run the Logs Insights investigation queries | `python src/insights.py` | local |
| 4 | Evaluate alarms and write the incident report | `python src/alarms.py` | local |
| 5 | Create a dashboard and alarms for your endpoint | `python src/cloudwatch_aws.py --create` | AWS, billable |

## Run it

```bash
aws-ml-course lab D4-L03-LAB                 # overview
aws-ml-course lab run D4-L03-LAB             # local steps
aws-ml-course lab run D4-L03-LAB --step 2    # one step
aws-ml-course lab validate D4-L03-LAB
aws-ml-course lab run D4-L03-LAB --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

1. **EMF.** Each log line carries an `_aws.CloudWatchMetrics` block, so CloudWatch creates `LatencyMs` and `Error` metrics (dimension ModelVersion) from the log itself: no PutMetricData calls in the request path.
2. **Metrics.** At +95 min p99 jumps from ~120 ms to ~1,400 ms and errors from ~0% to ~20%. Note the +85 min bin: one feature-store timeout pushes p99 to ~600 ms with only 1% errors. Noise looks like this.
3. **Queries.** `errors_by_type_and_version` puts all ValueErrors on v8. `latency_of_successful_v8` shows healthy requests are *not* slow, so the latency regression is a symptom of the errors (slow fallback), not a separate problem. `top_messages` names the field and the bad value.
4. **Alarms.** `error-rate-any` (threshold 0, 1 of 1) enters ALARM five times from background timeouts; that is alert fatigue. `p99-latency-high` and `error-rate-high` use 2 of 3 datapoints; the composite `page-oncall` requires both and pages once, ~10 minutes after the deployment.
5. **Report.** `output/incident_report.json` holds the timeline, evidence and remediation (roll back; blue/green with auto-rollback on these alarms; schema contract tests in CI).

Exam angles: ModelLatency vs OverheadLatency (and their units, microseconds); Invocation4XX (client) vs 5XX (model/container) errors; CloudWatch Logs Insights for ad hoc search; composite alarms to reduce noise; deployment guardrails with auto-rollback alarms (D3-L08).

## Expected output

p99 jumps from ~120 ms to ~1,400 ms and the error rate from ~0% to ~20% when v8 is deployed at +95 minutes.
Insights: 528 ValueErrors, all on v8, about monthly_fee '$39.00'; successful v8 requests keep a normal p99.
Alarms: error-rate-any fires repeatedly on background timeouts; the composite page-oncall alarm fires once, about 10 minutes after the deployment.

## Validation

`aws-ml-course lab validate D4-L03-LAB` runs `python validate.py`, which checks:

- The log lines are valid EMF
- The p99 regression after v8 is visible in the 5-minute metrics
- The top error is ValueError on v8 and successful v8 requests are not slow
- The incident report names the root cause
- The composite alarm paged within 15 minutes and stayed quiet before the deployment

## Exercises

1. Change `error-rate-high` to 1 out of 1 datapoints. How many times does it enter ALARM now, and does the composite still page only once?
2. Write a query that returns the p99 latency per 15-minute bin for v8 only (hint: add a field for the bin in a copy of insights.py).
3. The client rollout started 2 minutes before v8. Why did those requests succeed on v7? What does that tell you about where to fix the problem?
4. Which SageMaker metric would show the slow fallback path on a real endpoint: ModelLatency or OverheadLatency?

## Troubleshooting

| Problem | Fix |
|---|---|
| `cannot parse filter` | Use `field op value` with spaces around the operator, strings in quotes, and `and` between clauses |
| `FileNotFoundError` for output/metrics.json | Run the steps in order |
| Alarm never fires on the real endpoint | ModelLatency is in microseconds (500 ms = 500000); TreatMissingData=notBreaching keeps idle endpoints OK |
| `Set MLA_ENDPOINT_NAME` | Export the name of an InService endpoint before the AWS step |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D4-L03-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D4-L03-LAB         # local: python -m aws_ml_course.labkit clean
aws-ml-course lab cleanup D4-L03-LAB --aws   # AWS: deletes what the AWS steps created (type 'delete')
```

**Cost:** Local steps are free. The optional AWS step costs about $0.10 per alarm per month (3 alarms) and nothing for the dashboard if you have fewer than 3; delete them with `aws-ml-course lab cleanup D4-L03-LAB --aws`.
