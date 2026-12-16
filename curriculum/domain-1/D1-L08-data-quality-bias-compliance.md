# D1-L08 · Data Quality, Pre-training Bias, and Compliance

> **Domain 1 · Task 1.3 Validate data quality and manage bias** · ~60 minutes · Related labs: `D1-L04-LAB`, `D1-L06-LAB`
> Exam scope: MLA-C02 and MLA-C01. C02 adds bias metrics for text/image assets and prompt-response validation (see D1-L10).

## 1. Lesson overview

Before training, an ML engineer must prove that data is (a) **valid** —
complete, consistent, within expected ranges; (b) **representative and
fair** — no group is under-represented or systematically labelled
differently; and (c) **compliant** — sensitive data is protected, masked or
removed, and stays in the right jurisdiction. AWS provides **AWS Glue Data
Quality** and **AWS Glue DataBrew** for validation, **Amazon SageMaker
Clarify** for pre-training bias metrics, and **Amazon Macie**, **AWS KMS** and
masking techniques for compliance.

## 2. Learning objectives

1. Define data quality dimensions and implement rules with Glue Data Quality
   (DQDL) and DataBrew.
2. Compute and interpret Clarify pre-training bias metrics: Class Imbalance
   (CI), Difference in Proportions of Labels (DPL), KL divergence, and others.
3. Choose mitigation techniques: resampling, reweighting, synthetic data,
   collecting more data.
4. Protect PII/PHI with discovery (Macie, Comprehend), masking, tokenisation,
   anonymisation, and encryption (KMS).
5. Explain data residency and compliance considerations for ML datasets.

## 3. Technical foundations

### Data quality dimensions

Completeness (nulls), validity (types, ranges, formats), uniqueness
(duplicate keys), consistency (cross-field rules: `end_date >= start_date`),
timeliness (freshness), and accuracy (matches reality — hardest to test).

### Bias terminology (Clarify)

- **Facet:** the attribute defining a group (for example `gender`, `age_group`).
  *a* = advantaged/reference facet, *d* = disadvantaged facet.
- **Label values of interest:** the positive outcome (e.g. "loan approved").
- **CI (Class Imbalance):** `(n_a − n_d) / (n_a + n_d)` ∈ [−1, 1]. Near ±1
  means one facet barely appears.
- **DPL (Difference in Proportions of Labels):** `q_a − q_d`, where `q` is the
  proportion of positive labels in each facet. Large |DPL| means the training
  labels already favour one group.
- **KL / JS divergence, LP norm, TVD, KS:** distances between label
  distributions of the facets.
- **CDDL (Conditional Demographic Disparity in Labels):** disparity after
  conditioning on a subgroup variable (detects Simpson's paradox).

Pre-training metrics measure the **data**; post-training metrics (D2-L08)
measure the **model's predictions**.

## 4. Detailed explanations

### Validation with AWS Glue Data Quality

DQDL rulesets can run on Catalog tables or inside Glue ETL jobs (where you can
route failing records to a quarantine path). Example:

```
Rules = [
  RowCount > 1000,
  IsComplete "customer_id", IsUnique "customer_id",
  ColumnValues "age" between 18 and 100,
  ColumnValues "plan" in [ "basic", "standard", "premium" ],
  Completeness "usage_hours" >= 0.95,
  ColumnCorrelation "monthly_fee" "plan_rank" > 0.8,
  DataFreshness "ingest_ts" <= 24 hours
]
```

Glue DQ can also **recommend rules** by profiling data, and publishes results
to CloudWatch/EventBridge so pipelines can react.

### Pre-training bias with SageMaker Clarify

A Clarify processing job takes the dataset, a `DataConfig` (label, headers),
and a `BiasConfig` (facet, facet values or threshold, label values of interest)
and writes an analysis report (JSON + PDF/HTML) to S3, visible in SageMaker
Studio.

### Mitigation options

| Problem | Mitigation |
|---|---|
| Facet under-represented (large CI) | Collect more data; oversample (random, SMOTE); stratified sampling |
| Label imbalance across facets (large DPL) | Investigate label process; reweight samples; relabel |
| Overall class imbalance | Resampling, class weights (`scale_pos_weight` in XGBoost), threshold tuning, metrics like PR-AUC |
| Proxy features (zip code ~ race) | Remove/transform proxies; evaluate post-training bias |

Synthetic data (SMOTE, generative models) can fill gaps but may amplify
artifacts — validate on real data.

### Protecting sensitive data

- **Discovery:** **Amazon Macie** scans S3 for PII/financial/credential data
  using managed and custom data identifiers. **Amazon Comprehend** /
  **Comprehend Medical** detect PII/PHI entities in text (`DetectPiiEntities`).
- **De-identification techniques:**
  - *Masking/redaction:* `***-**-1234`.
  - *Tokenisation/pseudonymisation:* replace with a consistent surrogate (HMAC
    with a secret key) so joins still work.
  - *Generalisation/bucketing:* age → age band, zip → 3-digit prefix
    (k-anonymity style).
  - *Removal:* drop direct identifiers not needed for the model.
  - *Differential privacy* **[Advanced]**: calibrated noise on aggregates.
- **Encryption:** SSE-KMS at rest for S3/EBS/Feature Store; TLS in transit;
  inter-container traffic encryption for distributed training (D4-L06).
- **Residency:** keep data and training in approved Regions; use SCPs to deny
  other Regions; S3 Replication only to compliant Regions.

## 5. AWS service architecture

```
S3 raw ─► Macie discovery job ─► findings (EventBridge) ─► quarantine / alert
   │
   ├─► Glue ETL + Data Quality ruleset ─► pass → curated/   fail → quarantine/ + CloudWatch metric
   │           └─ PII masking (HMAC tokenization, Comprehend DetectPiiEntities for text)
   │
   └─► SageMaker Clarify (pre-training bias) ─► report in S3/Studio ─► pipeline condition (|DPL| < 0.1?)
All buckets: SSE-KMS (customer managed key), versioning, block public access, VPC endpoint policies
```

## 6. Python implementation

Compute CI and DPL by hand (what Clarify reports), used in the lab:

```python
import pandas as pd

def class_imbalance(df: pd.DataFrame, facet: str, disadvantaged) -> float:
    n_d = (df[facet] == disadvantaged).sum()
    n_a = (df[facet] != disadvantaged).sum()
    return (n_a - n_d) / (n_a + n_d)

def dpl(df: pd.DataFrame, facet: str, disadvantaged, label: str, positive=1) -> float:
    q_a = (df.loc[df[facet] != disadvantaged, label] == positive).mean()
    q_d = (df.loc[df[facet] == disadvantaged, label] == positive).mean()
    return q_a - q_d

print(class_imbalance(df, "age_group", "65+"), dpl(df, "age_group", "65+", "approved"))
```

Running Clarify (SageMaker Python SDK):

```python
from sagemaker import clarify

processor = clarify.SageMakerClarifyProcessor(role=role, instance_count=1, instance_type="ml.m5.xlarge")
data_config = clarify.DataConfig(s3_data_input_path=f"s3://{bucket}/features/loans/train.csv",
                                 s3_output_path=f"s3://{bucket}/clarify/pretraining/",
                                 label="approved", headers=columns, dataset_type="text/csv")
bias_config = clarify.BiasConfig(label_values_or_threshold=[1], facet_name="age", facet_values_or_threshold=[65])
processor.run_pre_training_bias(data_config=data_config, data_bias_config=bias_config, methods=["CI", "DPL", "KL"])
```

Pseudonymisation that preserves joinability:

```python
import hashlib, hmac, os
SECRET = os.environ["PSEUDONYM_KEY"].encode()   # from AWS Secrets Manager, never hardcoded

def pseudonymize(value: str) -> str:
    return hmac.new(SECRET, value.encode(), hashlib.sha256).hexdigest()[:16]

df["customer_token"] = df["email"].map(pseudonymize)
df = df.drop(columns=["email", "full_name", "phone"])
```

## 7. AWS CLI implementation

```bash
# Glue Data Quality: recommend and evaluate rules on a catalog table
aws glue start-data-quality-rule-recommendation-run \
  --data-source '{"GlueTable":{"DatabaseName":"mla_academy","TableName":"churn"}}' \
  --role arn:aws:iam::<acct>:role/mla-academy-glue
aws glue start-data-quality-ruleset-evaluation-run \
  --data-source '{"GlueTable":{"DatabaseName":"mla_academy","TableName":"churn"}}' \
  --role arn:aws:iam::<acct>:role/mla-academy-glue --ruleset-names churn-rules

# Macie: one-time sensitive data discovery job on a bucket
aws macie2 create-classification-job --job-type ONE_TIME --name mla-pii-scan \
  --s3-job-definition '{"bucketDefinitions":[{"accountId":"<acct>","buckets":["<bucket>"]}]}'

# Comprehend PII detection on a text sample
aws comprehend detect-pii-entities --language-code en \
  --text "Contact Jane Doe at jane@example.com or 555-0100."
```

## 8. Architecture diagram

```mermaid
flowchart LR
  RAW[(S3 raw)] --> MACIE[Amazon Macie] -->|findings| EB[EventBridge] --> SEC[Security team / quarantine]
  RAW --> ETL[Glue ETL<br/>mask + tokenize PII] --> DQ{Glue Data Quality}
  DQ -->|pass| CUR[(S3 curated, SSE-KMS)]
  DQ -->|fail| Q[(quarantine/)]
  CUR --> CLAR[Clarify pre-training bias]
  CLAR --> GATE{|DPL| and CI within policy?}
  GATE -->|yes| TRAIN[Training]
  GATE -->|no| MIT[Resample / reweight / collect data]
```

## 9. Practical engineering scenario

A lender trains a credit model. Clarify shows CI = 0.82 for applicants aged
65+ (only 9% of rows) and DPL = 0.21 (approval rate 21 points lower for 65+).
Compliance requires documented bias analysis, and the data contains SSNs.

**Response.** (1) Tokenise SSN with HMAC (key in Secrets Manager) before data
reaches the ML account; Macie confirms no raw SSNs remain. (2) Investigate the
DPL: historical approvals may encode past policy. (3) Mitigate by
oversampling the 65+ facet and reweighting, then measure **post-training**
bias (DPPL, DI) on the model (D2-L08). (4) Store Clarify reports with the
model version in the Model Registry for audit.

## 10. Hands-on lab

Practised in `D1-L04-LAB` (validation rules and quality report) and
`D1-L06-LAB` (bias metrics). In `D1-L06-LAB` step 3 you compute CI and DPL for
`age_group` in the churn data and compare results before/after oversampling.

## 11. Common mistakes

- Treating CI as "class imbalance of the label" — CI is about **facet** group
  sizes; label imbalance across facets is DPL.
- Removing the sensitive attribute and assuming the model is fair (proxies
  remain); keep it *aside* for measuring bias.
- Plain hashing of low-entropy identifiers (phone numbers) — reversible by
  brute force; use keyed HMAC.
- Using Macie to *mask* data — Macie discovers; masking happens in your ETL.
- Moving data out of an approved Region for a training experiment.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Clarify job fails "label not found" | Header/label mismatch or headerless CSV without `headers` | Pass `headers`; check label column name |
| DQ evaluation passes on bad data | Thresholds too loose; rules not covering failure mode | Add distribution/freshness rules; review recommended rules |
| Macie shows no findings for CSV in KMS bucket | Macie role lacks `kms:Decrypt` | Update key policy to allow Macie service-linked role |
| Joins break after anonymisation | Random tokens per run | Deterministic keyed HMAC with a managed secret |

## 13. Certification examination questions

**Q1.** Before training, an ML engineer must measure whether one demographic
group is under-represented in the dataset. Which SageMaker Clarify metric
measures this?

A. Difference in Proportions of Labels (DPL)
B. Class Imbalance (CI)
C. Disparate Impact (DI)
D. Accuracy Difference (AD)

<details><summary>Answer</summary>

**B.** CI compares facet group sizes. DPL compares positive label rates across
facets (pre-training). DI and AD are post-training metrics on predictions.
</details>

**Q2.** A dataset in S3 may contain credit card numbers and must be scanned
automatically, with findings sent to the security team. Which service?

A. Amazon Inspector
B. Amazon Macie
C. AWS Config
D. Amazon GuardDuty

<details><summary>Answer</summary>

**B.** Macie discovers sensitive data in S3 and publishes findings to
EventBridge/Security Hub. Inspector scans workloads for vulnerabilities;
Config tracks resource configuration; GuardDuty detects threats.
</details>

**Q3.** Data scientists need to join two datasets on customer email, but
emails must not be visible. What is the BEST approach?

A. Drop the email column from both datasets.
B. Replace emails with a deterministic keyed hash (HMAC) using a secret from AWS Secrets Manager.
C. Encrypt the bucket with SSE-S3.
D. Replace emails with random UUIDs in each dataset.

<details><summary>Answer</summary>

**B.** Deterministic keyed tokens preserve joinability without revealing
emails. Dropping (A) or random UUIDs (D) break joins; SSE-S3 (C) protects at
rest but users with access still see emails.
</details>

## 14. Knowledge assessment

1. Compute CI when facet *a* has 800 rows and facet *d* has 200.
2. What is the difference between pre-training and post-training bias?
3. Name three de-identification techniques.

<details><summary>Model answers</summary>

1. (800 − 200) / (800 + 200) = 0.6.
2. Pre-training metrics evaluate the dataset (representation and label
   distribution per facet); post-training metrics evaluate model predictions
   (for example DPPL, DI, recall difference).
3. Masking/redaction, tokenisation/pseudonymisation (keyed hashing),
   generalisation/bucketing (also suppression/removal, differential privacy).
</details>

Interactive: `aws-ml-course quiz D1-L08`.

## 15. Key takeaways

- Validate with rules as code (Glue DQ/DataBrew) and fail pipelines closed.
- Clarify pre-training: CI (group sizes), DPL (label rates), KL/JS/KS etc.
- Mitigate with data collection, resampling, reweighting; re-measure.
- Macie discovers; ETL masks/tokenises; KMS encrypts; SCPs enforce residency.

## 16. Official documentation and references

- Clarify pre-training bias metrics: https://docs.aws.amazon.com/sagemaker/latest/dg/clarify-measure-data-bias.html
- Class Imbalance (CI): https://docs.aws.amazon.com/sagemaker/latest/dg/clarify-bias-metric-class-imbalance.html
- AWS Glue Data Quality: https://docs.aws.amazon.com/glue/latest/dg/glue-data-quality.html
- Amazon Macie: https://docs.aws.amazon.com/macie/latest/user/what-is-macie.html
- Comprehend PII detection: https://docs.aws.amazon.com/comprehend/latest/dg/how-pii.html
- Data protection in SageMaker AI: https://docs.aws.amazon.com/sagemaker/latest/dg/data-protection.html
