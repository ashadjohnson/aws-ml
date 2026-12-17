# D4-L01-LAB · Detect data drift and data-quality violations the way SageMaker Model Monitor does

SageMaker Model Monitor compares what an endpoint receives with a baseline built from training data: a baseline job writes `statistics.json` and `constraints.json`, a schedule runs hourly or daily, and each run writes `constraint_violations.json` and CloudWatch metrics such as `feature_baseline_drift_<feature>`. This lab rebuilds that loop locally so you can see exactly which checks fire for which kinds of change, and why a stable window should raise nothing.

## Objectives

- Suggest a baseline (statistics.json and constraints.json) from training data
- Compute PSI and Kolmogorov-Smirnov drift scores and rank features by severity
- Produce constraint_violations.json with completeness, categorical, data-type and baseline-drift checks
- Catch an upstream unit bug that pure distribution checks describe only vaguely
- Render (and optionally create) a Model Monitor data-quality schedule for a real endpoint

## Prerequisites

- Lesson D4-L01 (and D1-L05 for distributions)
- Optional AWS step: an endpoint with data capture enabled (D3-L01-LAB) and an S3 bucket

## Packages

`pandas`, `numpy`, `scipy (installed with scikit-learn)`, `boto3 (optional AWS step)`

## AWS permissions (optional AWS steps only)

- sagemaker:CreateMonitoringSchedule, sagemaker:DeleteMonitoringSchedule, sagemaker:AddTags
- s3:PutObject on your bucket; iam:PassRole on the SageMaker execution role

## Files

| File | Purpose |
|---|---|
| `src/make_windows.py` | Baseline (5,000 rows), stable window and drifted window (usage down, support calls up, monthly_fee in cents for 30% of rows, new plan 'enterprise', 4% missing age) |
| `src/baseline.py` | Suggests statistics.json (distributions, completeness) and constraints.json (types, completeness, non-negative, categorical domains, drift threshold) |
| `src/drift.py` | Checks each window: completeness, categorical values, data type, non-negative, range (extra), PSI drift; KS p-values for comparison |
| `src/model_monitor_aws.py` | Renders the CreateMonitoringSchedule request; `--create` [AWS, billable] and `--delete` |
| `validate.py` | Checks the baseline, no false alarms on the stable window and the expected violations on the drifted one |

## Configuration

`comparison_threshold` in `output/constraints.json` (0.1, edited in src/baseline.py) is the drift threshold. For the AWS step set `MLA_ENDPOINT_NAME` (an endpoint with data capture enabled), `MLA_BUCKET`, `MLA_SAGEMAKER_ROLE_ARN`, and `MLA_MONITOR_IMAGE` outside us-east-1.

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Create baseline, stable and drifted windows (with a unit bug) | `python src/make_windows.py` | local |
| 2 | Suggest the baseline (statistics.json, constraints.json) | `python src/baseline.py` | local |
| 3 | Check both windows (constraint violations, PSI, KS) | `python src/drift.py` | local |
| 4 | Render the Model Monitor schedule request (local) | `python src/model_monitor_aws.py` | local |
| 5 | Create an hourly data-quality monitoring schedule on your endpoint | `python src/model_monitor_aws.py --create` | AWS, billable |

## Run it

```bash
aws-ml-course lab D4-L01-LAB                 # overview
aws-ml-course lab run D4-L01-LAB             # local steps
aws-ml-course lab run D4-L01-LAB --step 2    # one step
aws-ml-course lab validate D4-L01-LAB
aws-ml-course lab run D4-L01-LAB --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

1. **Baseline.** Model Monitor infers types and a completeness ratio per feature, a domain for every string feature, and `is_non_negative` for numbers. Look at `output/constraints.json`: that is the contract production data is held to.
2. **Stable window.** A different random sample of the same distribution produces PSI below 0.01 for every feature and zero violations. A monitor that alarms here would be useless.
3. **Drifted window.** Four kinds of change, four kinds of signal: covariate drift (`baseline_drift_check` on usage_hours and support_calls), a new category (`categorical_values_check` on plan), missing values (`completeness_check` on age) and a unit bug. The unit bug shows up as drift on monthly_fee, but only the range check says *what* happened (values about 100x larger), which is why teams add custom checks for known failure modes.
4. **PSI vs KS.** With thousands of rows, KS p-values are ~0 for any shift, even harmless ones. PSI is an effect size and makes a better alarm threshold.
5. **Schedule.** `output/monitoring_schedule_request.json` is the CreateMonitoringSchedule request for a DataQuality monitor: baseline files in S3, endpoint input from data capture, hourly cron, CloudWatch metrics on.

Exam angles: the four monitor types (data quality, model quality with ground-truth labels, bias drift with Clarify, feature attribution drift); data capture must be enabled on the endpoint; violations go to S3 and metrics to CloudWatch, where an alarm can trigger retraining.

## Expected output

window_stable: 0 violations, every PSI below 0.01.
window_drift: violations for plan (new value 'enterprise' and drift), monthly_fee (range_check ~98x, drift),
usage_hours and support_calls (baseline_drift_check), age (completeness_check). Top PSI features are "major" (>= 0.25).

## Validation

`aws-ml-course lab validate D4-L01-LAB` runs `python validate.py`, which checks:

- Baseline constraints cover all 8 features and include a monitoring_config
- The stable window has no violations
- The drifted window has drift on usage_hours and support_calls, a categorical violation on plan, a completeness violation on age and a range violation on monthly_fee
- The most drifted feature is ranked major
- The schedule request was rendered

## Exercises

1. Lower `comparison_threshold` to 0.005 and rerun steps 2 and 3. Does the stable window start to alarm? What does that tell you about choosing thresholds?
2. Fix the unit bug in a copy of window_drift.csv (divide fee values over 1000 by 100) and rerun drift.py on it. Which violations remain?
3. Add a `max_check` to constraints.json for monthly_fee and enforce it in drift.py.
4. Which Model Monitor type would catch a fall in precision when labels arrive a week later? What extra input does it need?

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: output/data/baseline.csv` | Run the steps in order: `aws-ml-course lab run D4-L01-LAB` |
| Stable window shows violations | You changed the seeds or thresholds; restore src/make_windows.py or raise comparison_threshold |
| `Set MLA_ENDPOINT_NAME, MLA_BUCKET and MLA_SAGEMAKER_ROLE_ARN first.` | Export the three variables before running the AWS step |
| Schedule runs fail with no captured data | Enable data capture on the endpoint and send traffic before the next hour |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D4-L01-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D4-L01-LAB         # local: python -m aws_ml_course.labkit clean
aws-ml-course lab cleanup D4-L01-LAB --aws   # AWS: deletes what the AWS steps created (type 'delete')
```

**Cost:** Local steps are free. The optional schedule runs one ml.m5.large processing job per hour (about $0.03 per run, roughly $20 per month) until you delete it with `aws-ml-course lab cleanup D4-L01-LAB --aws`.
