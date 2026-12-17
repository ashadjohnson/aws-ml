# D1-L06 · Feature Engineering, Feature Selection, and SageMaker Feature Store

> **Domain 1 · Task 1.2** · ~75 minutes · Lab: `D1-L06-LAB`
> Exam scope: MLA-C02 and MLA-C01. Point-in-time join internals are **[Advanced]**.

## 1. Lesson overview

Feature engineering turns raw columns into signals a model can learn from:
ratios, aggregates, time-based features, interactions. Feature *selection*
removes features that add noise, cost or leakage. **Amazon SageMaker Feature
Store** stores engineered features once and serves them consistently to
training (offline store) and real-time inference (online store), with
point-in-time correctness. This lesson combines the three.

## 2. Learning objectives

1. Engineer domain features: ratios, aggregates over windows, date parts,
   cyclical encodings, interactions.
2. Apply filter, wrapper and embedded feature-selection methods and explain
   their trade-offs.
3. Describe Feature Store concepts: feature groups, record identifier, event
   time, online/offline stores, ingestion, TTL.
4. Build a point-in-time-correct training set from an offline store.
5. Decide when Feature Store is worth it versus plain S3 tables.

## 3. Technical foundations

**Good features encode domain knowledge.** A churn model benefits from
`fee_per_usage_hour = monthly_fee / usage_hours` (value for money),
`support_calls_per_tenure_month`, "days since last login", "logins in last 7
days vs previous 7 days" (trend). Tree models can approximate some of these,
but explicit features make learning easier with less data.

**Time features.** Extract hour, day-of-week, month; encode cyclical values
with sine/cosine so 23:00 is close to 00:00: `hour_sin = sin(2π·hour/24)`.

**Feature selection methods**

| Family | Examples | Pros | Cons |
|---|---|---|---|
| Filter | Correlation, chi-squared, mutual information, variance threshold | Fast, model-agnostic | Ignores feature interactions |
| Wrapper | Recursive feature elimination (RFE), forward/backward selection | Considers model performance | Expensive, risk of overfitting selection |
| Embedded | L1 (Lasso) coefficients → zero, tree importances, permutation importance | Selection during training | Model-specific; impurity importance biased to high-cardinality features |

Also remove: near-constant features, duplicates, **highly correlated**
pairs (multicollinearity hurts linear model interpretability), and any feature
unavailable at prediction time (leakage!).

**Dimensionality reduction** (PCA, SageMaker's built-in PCA algorithm)
creates new combined features rather than selecting existing ones — useful for
very wide numeric data, at the cost of interpretability.

## 4. Detailed explanations

### Feature Store building blocks

- **Feature group:** a table of features with a schema (feature definitions:
  `Integral`, `Fractional`, `String`), a **record identifier** feature (e.g.
  `customer_id`) and an **event time** feature (ISO-8601 or Unix timestamp).
- **Online store:** low-latency (single-digit ms) key-value lookups of the
  *latest* record per identifier; optional TTL; `Standard` or `InMemory`
  storage tiers.
- **Offline store:** append-only history in S3 (Parquet, optionally Apache
  Iceberg table format) registered in the Glue Data Catalog — query with
  Athena to build training sets.
- **Ingestion:** `PutRecord` API (streaming), batch ingestion from Data
  Wrangler/Processing/Spark connector, `FeatureGroup.ingest()` in the SDK.
- **Feature processing:** SageMaker Feature Processor pipelines schedule
  feature computation.

### Point-in-time correctness

To train on "label at time T", you must join features **as they were at T**,
not today's values. Offline store keeps every record with its event time, so
a point-in-time (as-of) join selects, for each label row, the latest feature
record with `event_time <= label_time`. Joining current features to historic
labels leaks the future (e.g., `total_support_calls` includes calls made
*after* the customer churned).

### When to use Feature Store

Use it when **multiple models share features**, when you need **online
lookup at inference** with consistency to training, or when you need feature
**lineage, discovery and reuse** across teams. For a single batch model with
features computed in one pipeline, versioned Parquet in S3 is simpler.

## 5. AWS service architecture

```
Batch features: Processing / Glue / Data Wrangler ──ingest──┐
Streaming features: Flink / Lambda ──PutRecord─────────────┤
                                                            ▼
                                     Feature group "customer-features"
                            online store (latest, ms reads) │ offline store (S3 Parquet/Iceberg history)
                                       ▲                    │        │
           Real-time endpoint / Lambda │ GetRecord           │        └─► Glue Catalog ─► Athena point-in-time query
                                                            │                                  ▼
                                                            │                          training dataset (S3)
```

IAM: ingestion needs `sagemaker:PutRecord`; inference clients need
`sagemaker:GetRecord`/`BatchGetRecord`; the feature group's role needs S3
write and Glue catalog permissions for the offline store; KMS keys can encrypt
both stores.

## 6. Python implementation

Feature engineering and selection (local, used in the lab):

```python
import numpy as np, pandas as pd
from sklearn.feature_selection import mutual_info_classif

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["fee_per_usage_hour"] = out["monthly_fee"] / out["usage_hours"].clip(lower=1)
    out["calls_per_tenure_month"] = out["support_calls"] / out["tenure_months"].clip(lower=1)
    month = out["signup_date"].dt.month
    out["signup_month_sin"] = np.sin(2 * np.pi * month / 12)
    out["signup_month_cos"] = np.cos(2 * np.pi * month / 12)
    return out

X = add_features(train_df)[candidate_columns]
mi = mutual_info_classif(X, y_train, random_state=0)
ranking = pd.Series(mi, index=candidate_columns).sort_values(ascending=False)
selected = ranking[ranking > 0.002].index.tolist()   # filter method on TRAIN only
```

Creating and populating a feature group (SageMaker Python SDK):

```python
import time
from sagemaker.feature_store.feature_group import FeatureGroup

df["event_time"] = time.time()                          # Unix seconds (Fractional)
df["customer_id"] = df["customer_id"].astype("string")  # String identifier
fg = FeatureGroup(name="mla-academy-customer-features", sagemaker_session=session)
fg.load_feature_definitions(data_frame=df)              # infer Integral/Fractional/String
fg.create(
    s3_uri=f"s3://{bucket}/feature-store/",
    record_identifier_name="customer_id",
    event_time_feature_name="event_time",
    role_arn=role,
    enable_online_store=True,
    tags=[{"Key": "Project", "Value": "mla-academy"}],
)
while fg.describe()["FeatureGroupStatus"] == "Creating":
    time.sleep(5)
fg.ingest(data_frame=df, max_workers=4, wait=True)
```

Low-latency read at inference:

```python
import boto3
fs_runtime = boto3.client("sagemaker-featurestore-runtime")
record = fs_runtime.get_record(FeatureGroupName="mla-academy-customer-features",
                               RecordIdentifierValueAsString="C100042")["Record"]
features = {f["FeatureName"]: f["ValueAsString"] for f in record}
```

Point-in-time join in pandas (what the lab implements):

```python
training = pd.merge_asof(
    labels.sort_values("label_time"), feature_history.sort_values("event_time"),
    left_on="label_time", right_on="event_time", by="customer_id", direction="backward",
)
```

## 7. AWS CLI implementation

```bash
aws sagemaker list-feature-groups --name-contains mla-academy
aws sagemaker describe-feature-group --feature-group-name mla-academy-customer-features \
  --query '{Status:FeatureGroupStatus,Offline:OfflineStoreConfig.S3StorageConfig.ResolvedOutputS3Uri,Table:OfflineStoreConfig.DataCatalogConfig}'
aws sagemaker-featurestore-runtime get-record \
  --feature-group-name mla-academy-customer-features --record-identifier-value-as-string C100042
# Clean up (online store bills for storage and reads/writes)
aws sagemaker delete-feature-group --feature-group-name mla-academy-customer-features
```

## 8. Architecture diagram

```mermaid
flowchart LR
  SRC[(S3 curated)] --> PROC[Processing job<br/>feature engineering] -->|ingest| FG
  STREAM[Kinesis + Flink] -->|PutRecord| FG
  subgraph FG[Feature group: customer-features]
    ON[Online store<br/>latest record]
    OFF[(Offline store S3<br/>full history)]
  end
  OFF --> CAT[Glue Catalog] --> ATH[Athena point-in-time query] --> TRAIN[Training set]
  ON -->|GetRecord| EP[Real-time endpoint client]
```

## 9. Practical engineering scenario

Three teams (churn, upsell, credit risk) each compute "customer 30-day
usage" differently, and the churn endpoint calls a slow data warehouse at
inference time (p99 800 ms).

**Design.** A shared `customer-usage` feature group computed nightly by a
Feature Processor pipeline plus streaming updates via Lambda. The endpoint
client calls `GetRecord` (single-digit ms) and passes features to the model.
Training sets are built from the offline store with point-in-time joins, so
backtests are honest. Feature definitions and owners are discoverable in
Feature Store's catalog, removing duplicate logic.

## 10. Hands-on lab

`aws-ml-course lab D1-L06-LAB`:

1. Engineer ratio, cyclical and trend features.
2. Rank features with mutual information, L1 logistic regression and
   permutation importance; select a subset and compare validation AUC.
3. Demonstrate leakage: a "future" aggregate inflates AUC; the point-in-time
   join fixes it.
4. Generate Feature Store feature definitions JSON from the DataFrame.
5. *(Optional `--aws`)* create a feature group, ingest, read back, delete.

## 11. Common mistakes

- Features computed with information unavailable at prediction time.
- Feature selection on the full dataset before splitting (selection leakage).
- Trusting impurity-based importance with high-cardinality features.
- Using integer types for IDs in Feature Store (use `String`).
- Forgetting event time precision/time zones, breaking as-of joins.
- Leaving online stores running after experiments.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ValidationError` on ingest | DataFrame dtype `object` not mapped | Cast to `string`, numeric types before `load_feature_definitions` |
| Offline store empty right after ingest | Replication delay (minutes) | Wait; query by event time |
| Old values returned by GetRecord | Older event_time ingested later is ignored for online store | Ensure event_time increases for updates |
| Training AUC 0.99, production 0.70 | Leakage via non point-in-time features | As-of joins; audit feature timestamps |

## 13. Certification examination questions

**Q1.** A fraud model needs the latest customer features at inference with
millisecond latency, and the same feature values must be used to build
training data. Which solution meets the requirements?

A. Store features in S3 and read them with Athena at inference.
B. SageMaker Feature Store with online and offline stores enabled.
C. Store features in Amazon Redshift and query at inference.
D. Recompute features inside the endpoint from raw data.

<details><summary>Answer</summary>

**B.** The online store serves low-latency lookups and the offline store keeps
history for training from the same ingestion. Athena (A) and Redshift (C) are
too slow for per-request lookups; recomputation (D) risks skew and latency.
</details>

**Q2.** A training set joins today's customer aggregates to labels from 12
months ago. Validation scores are excellent but production performance is
poor. What is the MOST likely cause?

A. Underfitting
B. Data leakage from non point-in-time feature joins
C. Insufficient hyperparameter tuning
D. Class imbalance

<details><summary>Answer</summary>

**B.** Today's aggregates include information from after the label time, so
the model sees the future. Use point-in-time (as-of) joins.
</details>

**Q3.** Which feature selection method considers interactions with the model
but is the MOST computationally expensive?

A. Variance threshold
B. Mutual information filter
C. Recursive feature elimination
D. Pearson correlation

<details><summary>Answer</summary>

**C.** RFE is a wrapper method that repeatedly trains the model; filters (A, B,
D) are cheap and model-agnostic.
</details>

## 14. Knowledge assessment

1. What are the two mandatory special features of a feature group?
2. Explain a point-in-time join in one sentence.
3. Why might you drop one of two features with correlation 0.98?

<details><summary>Model answers</summary>

1. A record identifier feature and an event time feature.
2. For each label at time T, join the most recent feature values recorded at
   or before T for the same entity.
3. They carry nearly the same information; keeping both adds cost and
   instability (multicollinearity) without improving accuracy, especially for
   linear models.
</details>

Interactive: `aws-ml-course quiz D1-L06`.

## 15. Key takeaways

- Domain-driven features (ratios, windows, trends, cyclical time) matter.
- Filter → cheap; wrapper → expensive, model-aware; embedded → during training.
- Select features on training data only.
- Feature Store: online (latest, ms) + offline (history, S3/Glue) with
  record ID and event time; enables reuse and training/serving consistency.
- Point-in-time correctness prevents temporal leakage.

## 16. Official documentation and references

- SageMaker Feature Store: https://docs.aws.amazon.com/sagemaker/latest/dg/feature-store.html
- Feature Store concepts: https://docs.aws.amazon.com/sagemaker/latest/dg/feature-store-concepts.html
- Offline store queries: https://docs.aws.amazon.com/sagemaker/latest/dg/feature-store-offline.html
- Feature Processor: https://docs.aws.amazon.com/sagemaker/latest/dg/feature-store-feature-processing.html
- PCA algorithm: https://docs.aws.amazon.com/sagemaker/latest/dg/pca.html
- scikit-learn feature selection: https://scikit-learn.org/stable/modules/feature_selection.html
