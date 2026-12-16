# D1-L04 · Data Cleaning, Missing Values, and Outlier Detection

> **Domain 1 · Tasks 1.2, 1.3** · ~75 minutes · Lab: `D1-L04-LAB`
> Exam scope: MLA-C02 (skill 1.3.7 "clean data: outlier detection, imputation, deduplication") and MLA-C01.

## 1. Lesson overview

Real data is messy: missing values, impossible values, duplicates, mixed
units, inconsistent categories. Models trained on dirty data learn the dirt.
This lesson teaches a disciplined cleaning workflow — **profile → validate →
clean → re-validate** — the statistics behind imputation and outlier
detection, and the AWS tools that run it at scale (SageMaker Data Wrangler,
AWS Glue DataBrew, SageMaker Processing, Glue Data Quality).

## 2. Learning objectives

1. Profile a dataset and classify missingness as MCAR, MAR or MNAR.
2. Choose an imputation strategy (drop, mean/median/mode, constant +
   indicator, model-based) and justify it.
3. Detect outliers with z-score, IQR and Isolation Forest, and decide
   whether to cap, transform, remove or keep them.
4. Deduplicate exact and near-duplicate records.
5. Express validation rules as code and run cleaning in SageMaker
   Processing, Data Wrangler or DataBrew.

## 3. Technical foundations

### Missingness mechanisms

- **MCAR (missing completely at random):** missingness unrelated to any data
  (a sensor randomly drops packets). Dropping rows is unbiased but wastes data.
- **MAR (missing at random):** missingness depends on *observed* features
  (older customers skip the "income" field). Imputation conditioned on other
  features works.
- **MNAR (missing not at random):** missingness depends on the missing value
  itself (high earners hide income). The fact of missingness is informative —
  add a **missing indicator** feature.

### Imputation statistics

- **Mean** is optimal under squared error for symmetric distributions but is
  pulled by outliers. **Median** is robust for skewed data (income, usage).
- **Mode / "Unknown" category** for categorical columns.
- **KNN / iterative (MICE) imputation** models each feature from the others —
  better accuracy, higher cost, risk of leakage if fitted on all data.
- **Golden rule:** fit imputation statistics on the **training split only**,
  then apply to validation/test/inference (see D1-L09 on leakage).

### Outliers

- **Z-score:** `z = (x − μ) / σ`; flag `|z| > 3`. Assumes approximate
  normality; μ and σ are themselves distorted by outliers.
- **IQR rule:** flag `x < Q1 − 1.5·IQR` or `x > Q3 + 1.5·IQR`. Robust,
  distribution-free.
- **Modified z-score** using median and MAD: robust version of z.
- **Isolation Forest:** multivariate; isolates anomalies with few random
  splits. Also available as SageMaker's **Random Cut Forest** built-in
  algorithm for streaming/time-series anomalies.

Outliers are not always errors: a $50,000 transaction may be fraud — the
signal you want. Decide per business meaning: **remove** impossible values
(age = 250), **cap/winsorize** extreme-but-valid values for models sensitive
to scale (linear models), **log-transform** heavy-tailed features, or **keep**
for tree models (robust to monotonic scale).

## 4. Detailed explanations

### A cleaning workflow that survives production

1. **Profile:** row count, types, null %, cardinality, min/max, quantiles,
   duplicates. Data Wrangler's *Data Quality and Insights Report* and DataBrew
   *profile jobs* automate this.
2. **Validate:** codify expectations — schema, ranges, allowed categories,
   uniqueness — and fail fast in pipelines. Glue Data Quality (DQDL) or
   SageMaker Processing with custom checks.
3. **Clean:** apply deterministic, versioned transformations.
4. **Re-validate and record:** emit a quality report artifact with
   before/after metrics so the pipeline is auditable.

### Deduplication

- **Exact duplicates:** `df.drop_duplicates()` after normalising
  whitespace/case.
- **Key duplicates:** same `customer_id` with different values → keep latest
  by timestamp (`sort_values("updated_at").drop_duplicates("customer_id",
  keep="last")`).
- **Near duplicates** (fuzzy names, re-sent events): blocking + similarity, or
  AWS Glue's **FindMatches** ML transform for record matching.
- Deduplicate **before splitting**, otherwise identical rows land in train and
  test and inflate scores.

### Type and consistency fixes

Standardise units (cents vs dollars), category spellings (`"US"`, `"usa"`,
`"United States"`), date formats and time zones (store UTC), and enforce
dtypes (IDs as strings, not ints — leading zeros!).

### AWS tooling

| Tool | Strength | Typical user |
|---|---|---|
| **SageMaker Data Wrangler** (in SageMaker Canvas) | 300+ built-in transforms, quality/insights report, export to Processing job, Pipeline or Feature Store | ML engineer / data scientist |
| **AWS Glue DataBrew** | No-code recipes, profiling, scheduled jobs on S3/catalog data | Analyst / data engineer |
| **SageMaker Processing** | Your own pandas/scikit-learn/Spark code in a managed container; reproducible step in SageMaker Pipelines | ML engineer |
| **Glue ETL + Glue Data Quality** | Spark-scale cleaning with DQDL rules, catalog-integrated | Data engineer |

## 5. AWS service architecture

```
S3 raw/ ─► SageMaker Processing job (ScriptProcessor / SKLearnProcessor)
             input: /opt/ml/processing/input   (S3 → container)
             code:  clean.py (profile, validate, impute, dedupe, outliers)
             output:/opt/ml/processing/output/{clean,report} (container → S3)
                    │                            │
                    ▼                            ▼
            S3 curated/ (Parquet)      S3 reports/quality.json ─► CloudWatch metric / pipeline condition
```

The Processing job runs on ephemeral instances with the execution role;
inputs/outputs are S3 URIs mapped to local paths; the job can run inside a
VPC with network isolation.

## 6. Python implementation

```python
import numpy as np
import pandas as pd

def iqr_bounds(s: pd.Series, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr

def clean(df: pd.DataFrame, stats: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Fit cleaning statistics when `stats` is None (training), else apply them."""
    df = df.copy()
    df["region"] = df["region"].str.strip().str.lower()
    df = df.drop_duplicates()                                  # exact duplicates
    df = df.sort_values("signup_date").drop_duplicates("customer_id", keep="last")

    fit = stats is None
    stats = stats or {}
    for col in ["usage_hours", "monthly_fee", "age"]:
        df[f"{col}_was_missing"] = df[col].isna().astype(int)   # missing indicator
        if fit:
            stats[f"{col}_median"] = float(df[col].median())
        df[col] = df[col].fillna(stats[f"{col}_median"])
    if fit:
        stats["usage_bounds"] = iqr_bounds(np.log1p(df["usage_hours"]))
    lo, hi = stats["usage_bounds"]
    log_usage = np.log1p(df["usage_hours"]).clip(lo, hi)        # winsorize in log space
    df["usage_hours"] = np.expm1(log_usage)
    df["region"] = df["region"].fillna("unknown")
    return df, stats
```

Design choices: medians because usage is right-skewed; missing indicators
because missingness may be informative (MNAR); IQR computed on `log1p` usage
because heavy tails make raw-space IQR flag too many valid values; and the
`stats` dictionary separates *fit* from *apply* so the identical
transformation runs at inference time.

Running it as a SageMaker Processing job (SageMaker Python SDK v2):

```python
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.processing import ProcessingInput, ProcessingOutput

processor = SKLearnProcessor(framework_version="1.2-1", role=role,
                             instance_type="ml.m5.large", instance_count=1)
processor.run(
    code="clean.py",
    inputs=[ProcessingInput(source=f"s3://{bucket}/raw/churn/", destination="/opt/ml/processing/input")],
    outputs=[ProcessingOutput(source="/opt/ml/processing/output", destination=f"s3://{bucket}/curated/churn/")],
)
```

## 7. AWS CLI implementation

```bash
# DataBrew: profile a dataset (no-code statistics, nulls, outliers, correlations)
aws databrew create-dataset --name mla-churn-raw \
  --input '{"S3InputDefinition":{"Bucket":"<bucket>","Key":"raw/churn/churn.csv"}}'
aws databrew create-profile-job --name mla-churn-profile --dataset-name mla-churn-raw \
  --role-arn arn:aws:iam::<acct>:role/mla-academy-databrew \
  --output-location Bucket=<bucket>,Key=reports/databrew/
aws databrew start-job-run --name mla-churn-profile

# Glue Data Quality ruleset on a catalog table
aws glue create-data-quality-ruleset --name churn-rules \
  --target-table TableName=churn,DatabaseName=mla_academy \
  --ruleset 'Rules = [ IsComplete "customer_id", IsUnique "customer_id",
                       ColumnValues "age" between 18 and 100,
                       ColumnValues "plan" in ["basic","standard","premium"],
                       Completeness "usage_hours" > 0.95 ]'
```

## 8. Architecture diagram

```mermaid
flowchart LR
  RAW[(S3 raw/churn.csv)] --> PROF[DataBrew profile job<br/>or Data Wrangler report]
  PROF --> RULES[Validation rules<br/>DQDL / Python]
  RAW --> PROC[SageMaker Processing<br/>clean.py]
  RULES --> PROC
  PROC --> CUR[(S3 curated/ Parquet)]
  PROC --> REP[(S3 reports/quality.json)]
  REP --> GATE{Quality gate<br/>in pipeline}
  GATE -->|pass| TRAIN[Training step]
  GATE -->|fail| ALERT[SNS alert / stop]
```

## 9. Practical engineering scenario

Monthly churn retraining suddenly produces a worse model. Investigation shows
an upstream CRM change began sending `usage_hours` in *minutes* for 30% of
records, and 2% of rows are duplicated by a retry bug.

**Response.** Add validation rules: `usage_hours` 99th percentile must be
within ±50% of the previous month's (catches unit changes), `customer_id`
unique. Make the pipeline **fail closed** — stop before training and alert —
when rules fail. Fix: convert minutes to hours using a source flag,
deduplicate keeping the latest record. Store the quality report next to the
model artifacts for audit.

## 10. Hands-on lab

`aws-ml-course lab D1-L04-LAB` builds a reusable cleaning module:

1. Profile the dirty churn dataset (nulls, duplicates, outliers).
2. Implement and run the validation rules (expect failures on raw data).
3. Clean with fit/apply separation; re-validate (expect passes).
4. Compare z-score, IQR and Isolation Forest outlier detection.
5. Produce `output/quality_report.json`; validation checks its contents.

## 11. Common mistakes

- Imputing with statistics computed on the full dataset (leakage).
- Dropping all rows with any null — can discard most of the data and bias it.
- Treating every outlier as an error (fraud *is* the outlier).
- Z-score on heavily skewed data.
- Deduplicating after the train/test split.
- Silent `errors="coerce"` conversions that turn bad values into NaN without
  counting them.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Model great offline, poor in production | Imputation stats differ between training and inference code | Persist fitted stats/pipeline; reuse at inference |
| Too many rows flagged as outliers | Skewed distribution with z-score/IQR in raw space | Transform (log) first or use robust/multivariate methods |
| Row count drops sharply after cleaning | Over-aggressive `dropna` / dedupe key too coarse | Log counts per step; review dedupe key |
| Processing job fails with `AccessDenied` on output | Role lacks `s3:PutObject`/`kms:GenerateDataKey` | Fix IAM/KMS policy |

## 13. Certification examination questions

**Q1.** A feature `annual_income` is right-skewed with a few extreme but valid
values, and 8% of values are missing. Which imputation is MOST appropriate for
a linear model?

A. Replace missing values with the mean.
B. Replace missing values with the median and add a missing-indicator feature.
C. Drop all rows with missing income.
D. Replace missing values with zero.

<details><summary>Answer</summary>

**B.** The median is robust to skew/outliers, and the indicator preserves
information if missingness is informative. Mean (A) is distorted by extremes;
dropping (C) loses 8% of data and may bias; zero (D) is an artificial value.
</details>

**Q2.** An ML engineer needs a no-code way for analysts to profile S3 data
and build reusable cleaning recipes that run on a schedule. Which service?

A. AWS Glue DataBrew
B. Amazon Athena
C. SageMaker Model Monitor
D. Amazon Kinesis Data Analytics

<details><summary>Answer</summary>

**A.** DataBrew offers no-code profiling, recipes and scheduled jobs. Athena
is SQL; Model Monitor monitors deployed models; Kinesis Data Analytics (now
Managed Service for Apache Flink) is stream processing.
</details>

**Q3.** Which method detects anomalies that only appear in *combinations* of
features (for example, normal amount but unusual hour and distance together)?

A. Z-score on each feature
B. IQR on each feature
C. Isolation Forest / Random Cut Forest
D. Min-max scaling

<details><summary>Answer</summary>

**C.** Multivariate methods isolate points that are unusual jointly; univariate
z-score/IQR (A, B) examine one feature at a time; scaling (D) is not detection.
</details>

## 14. Knowledge assessment

1. Give an example of MNAR data and how you would handle it.
2. Why must imputation statistics be fitted only on training data?
3. When should you keep outliers?

<details><summary>Model answers</summary>

1. Patients skipping a pain-score question because pain is severe; impute
   but add a missing-indicator so the model can use the signal.
2. Using validation/test values to compute statistics leaks information about
   held-out data, inflating evaluation metrics; production has no access to
   future data.
3. When they are valid and informative (fraud, failures, VIP customers), or
   when the model is robust (trees). Remove only impossible/erroneous values.
</details>

Interactive: `aws-ml-course quiz D1-L04`.

## 15. Key takeaways

- Profile → validate → clean → re-validate, with reports as artifacts.
- Median + missing indicator is a strong default for skewed numerics.
- IQR is robust; z-score assumes normality; Isolation/Random Cut Forest
  catches multivariate anomalies.
- Fit cleaning statistics on train only; reuse them at inference.
- Data Wrangler / DataBrew (no/low code), Processing (code), Glue DQ (rules).

## 16. Official documentation and references

- SageMaker Processing: https://docs.aws.amazon.com/sagemaker/latest/dg/processing-job.html
- Data Wrangler data quality and insights report: https://docs.aws.amazon.com/sagemaker/latest/dg/data-wrangler-data-insights.html
- AWS Glue DataBrew: https://docs.aws.amazon.com/databrew/latest/dg/what-is.html
- AWS Glue Data Quality (DQDL): https://docs.aws.amazon.com/glue/latest/dg/dqdl.html
- Random Cut Forest algorithm: https://docs.aws.amazon.com/sagemaker/latest/dg/randomcutforest.html
- Glue FindMatches: https://docs.aws.amazon.com/glue/latest/dg/machine-learning.html
- scikit-learn imputation: https://scikit-learn.org/stable/modules/impute.html
