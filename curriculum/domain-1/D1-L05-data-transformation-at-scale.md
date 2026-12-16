# D1-L05 · Data Transformation at Scale with SageMaker Processing, Glue, and EMR

> **Domain 1 · Task 1.2** · ~60 minutes · Related labs: `D1-L04-LAB`, `D1-L06-LAB`, Project P1
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

Feature transformations — scaling, encoding, binning, log transforms,
tokenisation — are simple in a notebook on 10,000 rows. The engineering
challenge is running them **consistently** on 10 billion rows for training and
on one row at a time for inference. This lesson covers the transformations
the exam names and the AWS engines that execute them: SageMaker Processing,
AWS Glue (Spark), Amazon EMR, SageMaker Data Wrangler, and AWS Lambda for
lightweight event-driven transforms.

## 2. Learning objectives

1. Apply and justify numeric transforms: standardisation, min-max scaling,
   robust scaling, log/Box-Cox, binning.
2. Apply categorical encodings: one-hot, ordinal/label, target encoding,
   hashing; and text tokenisation basics.
3. Package transformations with scikit-learn `Pipeline`/`ColumnTransformer`
   so training and inference share code.
4. Choose an execution engine (Processing, Glue, EMR, Data Wrangler, Lambda)
   by data size, skills and operational constraints.
5. Use Spark on SageMaker Processing (`PySparkProcessor`) or Glue for
   distributed transforms.

## 3. Technical foundations

### Why scale?

Distance- and gradient-based models (k-NN, k-means, SVM, linear/logistic
regression with regularisation, neural networks) are sensitive to feature
magnitude: an income in dollars dominates an age in years. Tree models
(decision trees, Random Forest, XGBoost) split on thresholds and are
**invariant to monotonic scaling** — scaling them wastes effort.

| Transform | Formula | Use when |
|---|---|---|
| Standardisation (z) | (x − μ)/σ | Roughly symmetric features; linear models, NNs |
| Min-max | (x − min)/(max − min) → [0,1] | Bounded inputs, NN inputs, image pixels |
| Robust scaling | (x − median)/IQR | Outliers present |
| Log / log1p | log(1 + x) | Right-skewed, multiplicative effects (counts, money) |
| Box-Cox / Yeo-Johnson | power transform | Make data more Gaussian |
| Binning / quantisation | buckets (equal-width or quantile) | Non-linear effects for linear models; privacy |

### Encoding categories

- **One-hot:** one binary column per category. Safe for nominal data with low
  cardinality; explodes for high cardinality.
- **Ordinal/label encoding:** integers. Only for *ordered* categories (small <
  medium < large) or for tree models that tolerate arbitrary codes.
- **Target (mean) encoding:** replace category with the mean target. Powerful
  for high cardinality but **leaks** unless computed out-of-fold.
- **Feature hashing:** hash categories into a fixed number of buckets; bounded
  memory, small collision risk.
- **Embeddings:** learned dense vectors (neural networks; see D1-L10).

### Text basics

Tokenisation splits text into tokens (words, subwords via BPE/WordPiece).
Classic pipelines: lowercase → tokenize → remove stop words → stem/lemmatize →
bag-of-words or **TF-IDF** vectors. Modern pipelines use subword tokenizers and
embedding models. SageMaker **BlazingText** provides Word2Vec and fast text
classification.

## 4. Detailed explanations

### Training/serving skew

If training computes `log1p(usage)` in Spark but the inference service
forgets, predictions are garbage with no error. Defences:

1. **Single implementation**: a serialized scikit-learn `Pipeline` that
   includes preprocessing and the model, or an inference container that
   imports the same transform module (SageMaker *inference pipelines* chain a
   preprocessing container and a model container behind one endpoint).
2. **Feature Store**: compute features once, read the same values offline
   and online (D1-L06).
3. **Monitoring**: Model Monitor data-quality checks catch distribution
   mismatches (D4-L01).

### Engines compared

| Engine | Scale | Code | Ops | Notes |
|---|---|---|---|---|
| **SageMaker Processing** | 1–N instances; Spark via `PySparkProcessor` | Any container (SKLearn, Spark, PyTorch, your image) | Fully managed, ephemeral | Native step in SageMaker Pipelines; good for ML-specific transforms, evaluation, bias reports |
| **AWS Glue ETL** | Serverless Spark, auto scaling workers | PySpark/Scala, Glue Studio visual | Serverless | Catalog integration, bookmarks, DQ rules; data-engineering transforms |
| **Amazon EMR** (EC2/EKS/Serverless) | Massive, long-running | Spark, Hive, Presto, Flink | Highest (EC2) to low (Serverless) | Custom frameworks/versions, Spot fleets, existing Hadoop code |
| **SageMaker Data Wrangler** | Interactive sampling + export to Processing at scale | Visual (300+ transforms) + custom PySpark/pandas | Managed | Quick feature prototyping; exports flows to Processing jobs/Pipelines |
| **AWS Lambda** | Per event, 15 min, 10 GB memory | Any runtime | Serverless | Small per-file or per-record transforms; triggering heavier jobs |
| **Athena CTAS** | Serverless SQL | SQL | Serverless | Joins, aggregations, filters, format conversion |

### SageMaker Processing mechanics

A Processing job: (1) provisions instances; (2) downloads `ProcessingInput`s
from S3 to `/opt/ml/processing/...` (or streams with `s3_input_mode="Pipe"`);
(3) runs your container/script; (4) uploads `ProcessingOutput`s; (5)
terminates. `s3_data_distribution_type="ShardedByS3Key"` splits input files
across instances for parallelism. Billing is per second of instance time.

## 5. AWS service architecture

```
                   ┌──────────────── SageMaker Pipelines ────────────────┐
S3 curated/ ──►  ProcessingStep (SKLearnProcessor)  ─► S3 features/train,val,test
                 - fit ColumnTransformer on train only        + preprocessor.joblib
                 - transform all splits                         │
                 TrainingStep ◄──────────────────────────────────┘
                 Model = [preprocessor container] → [XGBoost container]  (inference pipeline)
```

## 6. Python implementation

A training/serving-consistent pipeline with scikit-learn:

```python
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, KBinsDiscretizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

numeric_log = ["usage_hours", "monthly_fee"]
numeric = ["support_calls"]
binned = ["tenure_months"]
categorical = ["plan", "region", "channel"]

preprocess = ColumnTransformer([
    ("log", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                      ("scale", StandardScaler())]), numeric_log),
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric),
    ("bin", KBinsDiscretizer(n_bins=5, encode="onehot-dense", strategy="quantile"), binned),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20))]), categorical),
])

model = Pipeline([("preprocess", preprocess), ("clf", LogisticRegression(max_iter=1000))])
model.fit(X_train, y_train)            # statistics fitted on training data only
joblib.dump(model, "model.joblib")      # one artifact = preprocessing + model
```

Key decisions: `handle_unknown="ignore"` prevents inference failures on new
categories; `min_frequency` groups rare categories to curb dimensionality;
quantile binning yields balanced bins for skewed tenure.

Distributed version with Spark on SageMaker Processing:

```python
from sagemaker.spark.processing import PySparkProcessor

spark = PySparkProcessor(base_job_name="mla-features", framework_version="3.3",
                         role=role, instance_type="ml.m5.xlarge", instance_count=4)
spark.run(submit_app="spark_features.py",
          arguments=["--input", f"s3://{bucket}/curated/churn/", "--output", f"s3://{bucket}/features/churn/"])
```

## 7. AWS CLI implementation

```bash
# Inspect running/completed Processing jobs
aws sagemaker list-processing-jobs --sort-by CreationTime --max-results 5
aws sagemaker describe-processing-job --processing-job-name <name> \
  --query '{Status:ProcessingJobStatus,Failure:FailureReason,Instances:ProcessingResources.ClusterConfig}'

# Run a Glue Spark job with job bookmarks enabled
aws glue start-job-run --job-name mla-churn-features \
  --arguments '{"--job-bookmark-option":"job-bookmark-enable","--output_path":"s3://<bucket>/features/churn/"}'
aws glue get-job-runs --job-name mla-churn-features --max-items 3

# EMR Serverless application for ad hoc Spark
aws emr-serverless create-application --name mla-spark --release-label emr-7.2.0 --type SPARK
```

## 8. Architecture diagram

```mermaid
flowchart LR
  CUR[(S3 curated)] --> DW[Data Wrangler flow<br/>prototype on sample]
  DW -->|export| PJ[SageMaker Processing job<br/>SKLearn or PySpark]
  CUR --> PJ
  CUR --> GJ[Glue ETL job<br/>Spark, bookmarks]
  PJ --> FEAT[(S3 features/ + preprocessor artifact)]
  GJ --> FEAT
  FEAT --> TR[Training job]
  PJ -. same transform code .-> INF[Inference container<br/>or inference pipeline]
```

## 9. Practical engineering scenario

A team prototypes 40 transforms in Data Wrangler on a 50,000-row sample. The
full dataset is 2 TB and must be refreshed nightly, then used by a SageMaker
Pipeline.

**Decision.** Export the Data Wrangler flow to a **Processing job** step in
SageMaker Pipelines (Data Wrangler generates the job and runs the flow on
Spark at full scale). Use `ShardedByS3Key` and multiple instances. Persist the
fitted transforms; deploy as an **inference pipeline** (preprocessing
container + model) so the endpoint applies identical transforms. If the data
engineering team already owns Glue jobs for the same tables, keep generic
cleaning in Glue and ML-specific feature logic in Processing — separate
ownership, single source of truth per feature.

## 10. Hands-on lab

Transformations are practised in `D1-L06-LAB` (feature engineering pipeline)
and `D1-L04-LAB` (cleaning). Extra exercise:

1. In `labs/domain-1/lab-04-feature-engineering/src/features.py`, swap
   `StandardScaler` for `RobustScaler` and compare the logistic-regression AUC.
2. Replace one-hot encoding of `region` with target encoding using
   `sklearn.preprocessing.TargetEncoder` (cross-fitted) and note the change.

## 11. Common mistakes

- Scaling features for tree models (harmless but pointless) — or *not*
  scaling for k-means/SVM/NNs (harmful).
- One-hot encoding a 100,000-category ID column.
- Label-encoding nominal categories for linear models (imposes fake order).
- Target encoding computed on the full dataset (leakage).
- Re-implementing transforms separately in the inference service (skew).
- Using Lambda for multi-GB transforms (time/memory limits).

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Inference error "unknown category" | Encoder fitted without `handle_unknown` | Use `handle_unknown="ignore"` or an "other" bucket |
| Processing job slow on one instance while others idle | `FullyReplicated` input or few large files | `ShardedByS3Key` and more, smaller files |
| Spark OOM in Glue | Skewed join keys or too-small workers | Salting, G.2X workers, repartition |
| Production accuracy collapses after deploy | Training/serving skew | Single pipeline artifact; inference pipeline; Model Monitor |

## 13. Certification examination questions

**Q1.** A dataset has a `country` feature with 180 values and an `item_id`
with 2 million values. A logistic regression model is planned. Which encoding
approach is MOST appropriate?

A. One-hot encode both features.
B. Label-encode both features.
C. One-hot encode `country`; use feature hashing or cross-fitted target encoding for `item_id`.
D. Drop both features.

<details><summary>Answer</summary>

**C.** One-hot is fine at 180 values; 2 million one-hot columns is impractical,
so hashing or out-of-fold target encoding bounds dimensionality. Label encoding
(B) imposes false order on nominal data for linear models.
</details>

**Q2.** Which models generally do NOT require feature scaling? (Choose 2.)

A. XGBoost
B. k-means
C. Random Forest
D. Support vector machine
E. Neural network

<details><summary>Answer</summary>

**A and C.** Tree-based models split on thresholds and are invariant to
monotonic transformations. k-means, SVM and neural networks are distance or
gradient based and need scaling.
</details>

**Q3.** An ML engineer must run existing scikit-learn preprocessing code as a
managed, reproducible step in SageMaker Pipelines with minimal changes. What
should they use?

A. AWS Glue Python shell job
B. SageMaker Processing with `SKLearnProcessor`
C. Amazon EMR on EC2
D. AWS Lambda

<details><summary>Answer</summary>

**B.** Processing runs scikit-learn scripts in a managed container and is a
native Pipelines step (ProcessingStep). Glue (A) and EMR (C) are possible but
not native pipeline steps; Lambda (D) has time/memory limits.
</details>

## 14. Knowledge assessment

1. What is training/serving skew and two ways to prevent it?
2. When would you choose quantile binning over equal-width binning?
3. Why does target encoding risk leakage, and how do you mitigate it?

<details><summary>Model answers</summary>

1. A mismatch between features at training and inference time. Prevent with a
   single serialized preprocessing+model pipeline (or SageMaker inference
   pipeline) and with a feature store serving identical values; detect with
   data-quality monitoring.
2. For skewed distributions, so each bin has roughly equal counts instead of
   most rows falling in one bin.
3. Each row's encoding includes its own label. Use out-of-fold (cross-fitted)
   means, smoothing toward the global mean, and fit only on training data.
</details>

Interactive: `aws-ml-course quiz D1-L05`.

## 15. Key takeaways

- Scale for distance/gradient models; not needed for trees.
- One-hot for low-cardinality nominal; hashing/target encoding for high.
- Package preprocessing with the model to avoid skew.
- Processing = ML-native managed jobs; Glue = serverless data engineering;
  EMR = maximum control; Data Wrangler = visual prototyping that exports to
  Processing; Lambda = small event-driven transforms.

## 16. Official documentation and references

- SageMaker Processing with Spark: https://docs.aws.amazon.com/sagemaker/latest/dg/use-spark-processing-container.html
- Data Wrangler transforms: https://docs.aws.amazon.com/sagemaker/latest/dg/data-wrangler-transform.html
- Inference pipelines: https://docs.aws.amazon.com/sagemaker/latest/dg/inference-pipelines.html
- AWS Glue ETL jobs: https://docs.aws.amazon.com/glue/latest/dg/author-job-glue.html
- Amazon EMR Serverless: https://docs.aws.amazon.com/emr/latest/EMR-Serverless-UserGuide/emr-serverless.html
- BlazingText: https://docs.aws.amazon.com/sagemaker/latest/dg/blazingtext.html
- scikit-learn preprocessing: https://scikit-learn.org/stable/modules/preprocessing.html
