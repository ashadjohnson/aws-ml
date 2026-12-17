# D1-L01 · Data Formats and Storage for Machine Learning

> **Domain 1 · Task 1.1 Collect and store data** · ~60 minutes · Lab: `D1-L01-LAB`
> Exam scope: MLA-C02 and MLA-C01. Content marked **[Advanced]** goes beyond the exam.

## 1. Lesson overview

Every ML system starts with bytes on disk. Before you can engineer a single
feature, you must decide *how* data is encoded (CSV, JSON, Parquet, ORC, Avro,
RecordIO-protobuf), *where* it lives (Amazon S3, Amazon EFS, Amazon FSx for
Lustre, Amazon EBS, a database), and *how* training and inference jobs will
read it (File mode, Fast File mode, Pipe mode). These choices determine query
cost in Athena, training start-up time in SageMaker AI, and whether a
100-GB dataset streams in minutes or hours.

This lesson builds the mental model you need to answer exam questions such as
"which format minimises Athena cost?" or "which storage gives the lowest
latency for a distributed training job that re-reads the same files every
epoch?" and to make the same decisions in production.

## 2. Learning objectives

By the end of this lesson you can:

1. Distinguish structured, semi-structured and unstructured data and name a
   suitable AWS storage service for each.
2. Explain row-oriented (CSV, JSON, Avro) versus column-oriented (Parquet, ORC)
   formats and predict their effect on query cost and compression.
3. Choose between Amazon S3, EFS, FSx for Lustre and EBS for ML training data.
4. Select SageMaker training input modes (File, Fast File, Pipe) and data
   formats accepted by built-in algorithms (CSV, RecordIO-protobuf, Parquet).
5. Design an S3 layout (prefixes, partitions, storage classes, lifecycle) for
   an ML data lake and convert CSV to partitioned Parquet with Python.

## 3. Technical foundations

**Structured data** has a fixed schema of typed columns: transaction tables,
customer records. **Semi-structured data** carries its own schema per record:
JSON events, logs, Avro messages. **Unstructured data** has no tabular schema:
images, audio, PDFs, free text. Most ML pipelines convert all three into a
numeric representation (a feature matrix or tensor), but storage decisions are
made on the *raw* form.

**Row vs column orientation.** A row-oriented file stores each record
contiguously: `id,amount,country\n1,9.99,US\n2,...`. Reading one column still
reads every byte of every row. A column-oriented file stores all values of a
column together, in *row groups* (Parquet) or *stripes* (ORC), with
per-column statistics (min, max, null count). Three consequences follow:

- **Projection pushdown:** a query that needs 3 of 40 columns reads ~3/40 of
  the data.
- **Predicate pushdown:** statistics let the reader skip row groups whose
  min/max cannot satisfy `WHERE amount > 1000`.
- **Compression:** similar values sit together, so dictionary and run-length
  encoding plus Snappy/ZSTD compress far better than gzip over CSV.

**Splittability.** Distributed engines (Spark, Athena, SageMaker distributed
training with ShardedByS3Key) parallelise by splitting files. Uncompressed CSV
and Parquet are splittable; a single large `gzip` CSV is *not* (one worker must
decompress it serially). Prefer many files of 100 MB–1 GB, not one giant file
and not millions of tiny ones (the "small files problem" increases S3 request
cost and scheduling overhead).

**Schema evolution.** Avro stores the writer schema with the data and supports
adding fields with defaults, which is why it is common for streaming (Kafka,
Kinesis). Parquet supports adding columns; renaming is harder.

## 4. Detailed explanations

### Format comparison

| Format | Orientation | Schema | Splittable | Typical ML use |
|---|---|---|---|---|
| CSV | Row | None (header only) | Yes (uncompressed) | Built-in algorithm input, small datasets, interchange |
| JSON / JSON Lines | Row | Self-describing | JSON Lines: yes | Events, API payloads, Ground Truth manifests |
| Parquet | Column | Embedded, typed | Yes | Data lakes, Athena/Glue/Spark analytics, feature tables |
| ORC | Column | Embedded, typed | Yes | Hive/EMR ecosystems; similar benefits to Parquet |
| Avro | Row | Embedded (JSON schema) | Yes | Streaming, schema evolution, Kafka/MSK |
| RecordIO-protobuf | Row (binary records) | Protobuf | Yes | SageMaker built-in algorithms with Pipe mode |
| Images/audio (JPEG, PNG, WAV) | Object | None | Per file | Computer vision, speech; often packed into shards |

### Choosing a format — rules of thumb

- **Analytics or feature engineering on a data lake →** Parquet (or ORC)
  partitioned by a commonly filtered column such as `date`.
- **Training a SageMaker built-in algorithm →** check the algorithm's
  documentation: XGBoost accepts CSV (target in the **first** column, no
  header), LibSVM, Parquet and RecordIO-protobuf; Linear Learner and
  Factorization Machines accept RecordIO-protobuf and CSV.
- **Streaming ingestion →** JSON or Avro records into Kinesis/MSK, landed by
  Amazon Data Firehose, which can convert JSON to Parquet/ORC on the way to S3
  using a Glue Data Catalog table as schema.
- **Large image datasets →** shard thousands of small images into larger files
  (for example WebDataset tar shards or RecordIO) to avoid per-object
  overhead.

### Storage services for ML

- **Amazon S3** is the default data lake: 11 nines of durability, virtually
  unlimited scale, lifecycle policies, versioning, encryption, and native
  integration with every ML service. Throughput scales with parallelism and
  prefixes (each prefix supports at least 3,500 PUT and 5,500 GET requests per
  second).
- **Amazon EFS** is a shared, elastic NFS file system. Useful when many
  notebooks or training jobs need POSIX access to the same files, or when code
  and data must be shared across instances.
- **Amazon FSx for Lustre** is a high-performance parallel file system that
  can be *linked to an S3 bucket* (lazy-loads objects on first access). It
  delivers sub-millisecond latency and hundreds of GB/s throughput, ideal for
  large distributed training jobs that read the same data every epoch.
- **Amazon EBS** is block storage attached to one instance (the training
  instance's ML storage volume is EBS). In File mode, SageMaker copies the
  dataset onto this volume before training starts.
- **Databases** (Amazon RDS, Amazon DynamoDB, Amazon Redshift) are sources,
  not training stores; extract to S3 (for example Redshift `UNLOAD ... FORMAT
  PARQUET`) before training.

### SageMaker training input modes

| Mode | How it works | When to use |
|---|---|---|
| **File** (default) | Downloads the whole channel from S3 to the instance's EBS volume before training. | Small/medium datasets; algorithms that need random access. Start-up time grows with data size. |
| **Fast File** | Exposes S3 objects as a POSIX file system and streams on demand; training starts immediately. | Large datasets, file-based frameworks (PyTorch/TensorFlow) without code changes. |
| **Pipe** | Streams data from S3 through a Unix named pipe (FIFO). | Built-in algorithms that support it (RecordIO-protobuf), very large sequential reads. |
| **FSx for Lustre / EFS** channels | Training mounts the file system. | Repeated epochs over the same large data; shared datasets across jobs. |

The `S3DataDistributionType` of a channel controls distributed training:
`FullyReplicated` copies everything to every instance; `ShardedByS3Key` gives
each instance a disjoint subset of objects.

**[C01 only — removed from C02]** MLA-C01 skill 1.3 included "configuring data
to load into the model training resource (for example, Amazon EFS, Amazon
FSx)". C02 removed that skill statement, but you still need the knowledge in
practice.

### S3 layout for an ML data lake

```
s3://<prefix>-ml-data-<account>/
  raw/source=crm/ingest_date=2026-12-01/part-0000.json      # immutable, as received
  curated/churn/dt=2026-12-01/part-0000.snappy.parquet       # cleaned, typed, partitioned
  features/churn/v3/train/ validation/ test/                 # model-ready, versioned
  models/churn/2026-12-01T10-00/model.tar.gz                 # training output
```

Use **S3 Lifecycle** rules to move `raw/` to S3 Standard-IA or Glacier after
30–90 days, keep curated data in Standard (or Intelligent-Tiering), and enable
**versioning** on buckets that hold training data so you can reproduce a model
from the exact bytes it saw.

## 5. AWS service architecture

```
 Sources ─────────────► Landing (raw) ──► Curated ──────────► Model-ready ─────► Training
 RDS / app DB  (DMS, Glue)   S3 raw/      Glue ETL / SM        S3 features/      SageMaker Training
 Event streams (Firehose)   JSON/CSV      Processing →         train/val/test    File / Fast File / Pipe
 Files (DataSync)                          Parquet             Feature Store      or FSx for Lustre
                                │
                                └── AWS Glue Data Catalog (schemas) ─► Amazon Athena (SQL, EDA)
```

Key integration points:

- **IAM:** the SageMaker execution role needs `s3:GetObject`/`s3:ListBucket`
  on input prefixes and `s3:PutObject` on the output prefix; if objects use
  SSE-KMS, also `kms:Decrypt` (and `kms:GenerateDataKey` to write).
- **Encryption:** default bucket encryption (SSE-S3 or SSE-KMS) protects data
  at rest; S3 Bucket Keys reduce KMS request cost.
- **Networking:** a **gateway VPC endpoint for S3** lets training jobs in
  private subnets read data without internet access.

## 6. Python implementation

The script below (also used in the lab) converts a CSV extract into
Snappy-compressed Parquet partitioned by month and compares sizes and read
cost.

```python
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

src = Path("output/churn.csv")
df = pd.read_csv(src, parse_dates=["signup_date"])

# 1. Enforce types explicitly: never let inference guess IDs as integers.
df = df.astype({"customer_id": "string", "plan": "category", "region": "category"})
df["signup_month"] = df["signup_date"].dt.strftime("%Y-%m")  # partition key

# 2. Write a Hive-style partitioned dataset: signup_month=2024-01/part-0.parquet
table = pa.Table.from_pandas(df, preserve_index=False)
pq.write_to_dataset(
    table,
    root_path="output/parquet/churn",
    partition_cols=["signup_month"],
    compression="snappy",
)

# 3. Column projection + predicate pushdown: read 2 columns for one month only.
dataset = ds.dataset("output/parquet/churn", format="parquet", partitioning="hive")
subset = dataset.to_table(
    columns=["customer_id", "churned"],
    filter=ds.field("signup_month") == "2025-06",
)
print(subset.num_rows, "rows read from one partition")
```

Implementation decisions:

- `partition_cols` creates `key=value` folders that Glue crawlers and Athena
  recognise as partitions, so `WHERE signup_month='2025-06'` scans one folder.
- Choose partition keys with **moderate cardinality** (dates, regions). A
  customer-ID partition would create millions of tiny files.
- `preserve_index=False` avoids writing pandas' index as a junk column.

Uploading with boto3 (only in the lab's optional AWS step):

```python
import boto3

s3 = boto3.client("s3")
s3.upload_file(
    "output/parquet/churn/signup_month=2025-06/part-0.parquet",
    bucket, "curated/churn/signup_month=2025-06/part-0.parquet",
    ExtraArgs={"ServerSideEncryption": "aws:kms"},  # uses the bucket's KMS key
)
```

## 7. AWS CLI implementation

```bash
# Create a bucket with default encryption, versioning and public access blocked
BUCKET="mla-academy-data-$(aws sts get-caller-identity --query Account --output text)"
aws s3api create-bucket --bucket "$BUCKET" --region us-east-1
aws s3api put-public-access-block --bucket "$BUCKET" \
  --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-versioning --bucket "$BUCKET" --versioning-configuration Status=Enabled
aws s3api put-bucket-encryption --bucket "$BUCKET" --server-side-encryption-configuration \
  '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"aws:kms"},"BucketKeyEnabled":true}]}'

# Sync the partitioned Parquet dataset (multipart, parallel by default)
aws s3 sync output/parquet/churn "s3://$BUCKET/curated/churn/"

# Lifecycle: raw data to Standard-IA after 30 days, Glacier Flexible Retrieval after 180
aws s3api put-bucket-lifecycle-configuration --bucket "$BUCKET" --lifecycle-configuration '{
  "Rules":[{"ID":"raw-tiering","Filter":{"Prefix":"raw/"},"Status":"Enabled",
    "Transitions":[{"Days":30,"StorageClass":"STANDARD_IA"},{"Days":180,"StorageClass":"GLACIER"}]}]}'

# Inspect sizes per prefix
aws s3 ls "s3://$BUCKET/curated/churn/" --recursive --summarize --human-readable
```

## 8. Architecture diagram

```mermaid
flowchart LR
  subgraph Sources
    A[Operational DB] -->|AWS DMS / Glue JDBC| R
    B[Clickstream] -->|Amazon Data Firehose<br/>JSON to Parquet| R
    C[On-prem files] -->|AWS DataSync| R
  end
  R[(S3 raw/<br/>immutable)] --> T[Glue ETL or<br/>SageMaker Processing]
  T --> CU[(S3 curated/<br/>Parquet, partitioned)]
  CU --> F[(S3 features/<br/>train / val / test)]
  CU -.schema.-> GC[Glue Data Catalog] --> ATH[Amazon Athena]
  F -->|File / Fast File / Pipe| TR[SageMaker Training]
  F -->|lazy load| FSX[FSx for Lustre] --> TR
```

## 9. Practical engineering scenario

A retailer exports 400 GB/day of clickstream as gzip-compressed CSV into a
single S3 prefix. Analysts complain Athena queries cost $2 each and take
minutes; the weekly SageMaker training job spends 50 minutes downloading data
in File mode before the first epoch.

**Engineering response.** (1) Configure Firehose record-format conversion to
write Snappy Parquet partitioned by `event_date` — Athena now reads only the
columns and days a query needs (typically a 10–30× cost cut). (2) Compact small
files into ~256 MB objects with a nightly Glue job. (3) Switch the training job
to **Fast File mode** (or FSx for Lustre linked to the bucket if many epochs
re-read the data), removing the download phase. (4) Add a lifecycle rule
moving raw CSV to Glacier after 90 days. Each change is independently
testable and reversible.

## 10. Hands-on lab

Run `aws-ml-course lab D1-L01-LAB`. You will:

1. Generate a synthetic churn dataset (5,000 customers with realistic quality
   issues).
2. Convert CSV → partitioned Parquet and measure the size reduction.
3. Benchmark full-scan vs column-projected vs partition-pruned reads.
4. *(Optional, `--aws`, costs < $0.01)* upload the dataset to an encrypted,
   versioned S3 bucket and verify encryption headers.
5. Validate (`aws-ml-course lab validate D1-L01-LAB`) and clean up.

## 11. Common mistakes

- Writing one huge gzip CSV — unsplittable, single-threaded reads.
- Partitioning by a high-cardinality key (user ID), creating millions of tiny
  files and slow S3 listing.
- Forgetting that XGBoost CSV input requires the **label in the first column**
  and **no header row**.
- Leaving SageMaker in File mode for a multi-TB dataset, then paying for idle
  GPU time during the download.
- Using EFS for a throughput-bound distributed training job where FSx for
  Lustre fits better (or vice versa for a small shared notebook workspace).
- Not enabling versioning, so a model cannot be reproduced after the source
  data is overwritten.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Athena query scans the whole table despite `WHERE dt=...` | Partitions not registered in the Data Catalog | Run the crawler, `MSCK REPAIR TABLE`, or use partition projection |
| `AccessDenied` reading training data | Execution role lacks `s3:GetObject` or `kms:Decrypt` | Add the actions on the specific prefix and KMS key |
| Training stuck in "Downloading" | File mode with large dataset | Fast File mode, Pipe mode, or FSx for Lustre |
| Parquet columns appear as strings in Athena | Schema inferred from CSV, or mixed types across files | Cast explicitly before writing; enforce a schema |
| `ClientError: SlowDown` (HTTP 503) | Too many requests to one prefix | Spread keys across prefixes; add retries with backoff |

## 13. Certification examination questions

**Q1.** A data science team stores 5 TB of event data as CSV in S3 and queries
3 of 60 columns in Amazon Athena, filtered by date. Which change MOST reduces
query cost?

A. Compress the CSV files with gzip.
B. Convert to Apache Parquet partitioned by date.
C. Move the data to S3 Standard-IA.
D. Increase the Athena workgroup's query concurrency.

<details><summary>Answer</summary>

**B.** Columnar Parquet lets Athena read only the 3 needed columns and
partitioning skips dates outside the filter; Athena bills per byte scanned.
Gzip (A) helps somewhat but still reads every column; storage class (C)
affects storage cost, not scan cost; concurrency (D) affects throughput.
</details>

**Q2.** A distributed PyTorch training job on 8 GPU instances reads the same
2-TB image dataset in S3 for 50 epochs. Start-up is slow and GPUs are
underutilised waiting for I/O. Which storage option BEST improves throughput?

A. SageMaker File mode with a larger EBS volume.
B. Amazon FSx for Lustre linked to the S3 bucket.
C. Amazon S3 Glacier Instant Retrieval.
D. Amazon EBS snapshots attached to each instance.

<details><summary>Answer</summary>

**B.** FSx for Lustre provides a high-throughput, low-latency parallel file
system that lazy-loads from S3 and serves repeated epochs from the file
system. File mode (A) still copies 2 TB to each instance before training.
Glacier (C) is archival. EBS snapshots (D) are per-instance and add
operational overhead.
</details>

**Q3.** Which input format and layout does the SageMaker built-in XGBoost
algorithm expect when you provide CSV training data?

A. Header row, label in the last column.
B. No header, label in the first column.
C. Header row, label column named `target`.
D. JSON Lines with a `label` field.

<details><summary>Answer</summary>

**B.** For CSV input, built-in XGBoost expects no header and the target
variable in the first column.
</details>

## 14. Knowledge assessment

Answer in your own words, then reveal the model answers.

1. Why does a columnar format reduce both storage and query cost?
2. When would you pick Fast File mode over Pipe mode?
3. What is the "small files problem" and how do you fix it?

<details><summary>Model answers</summary>

1. Values of one column are stored together, so compression is much better
   and engines read only the referenced columns (and skip row groups using
   statistics).
2. Fast File works with any file-based training script without code changes
   and supports random access; Pipe mode requires the algorithm/framework to
   read a sequential stream (common with RecordIO-protobuf built-ins).
3. Millions of tiny objects increase S3 request costs, listing time and
   per-file scheduling overhead in Spark/Athena. Compact them into 128 MB–1 GB
   files with a periodic Glue/Spark job or Firehose buffering.
</details>

Then run the interactive check: `aws-ml-course quiz D1-L01`.

## 15. Key takeaways

- Parquet/ORC + partitioning is the default for analytical ML data on S3.
- Match file format to the consumer: built-in algorithms have specific input
  requirements; streaming favours JSON/Avro.
- S3 is the system of record; FSx for Lustre accelerates repeated
  high-throughput reads; EFS is shared POSIX storage; EBS is per-instance.
- Training input mode is a cost lever: File mode downloads first, Fast File
  and Pipe stream.
- Encrypt, version, block public access, and use lifecycle policies from day
  one.

## 16. Official documentation and references

- Amazon S3 User Guide: https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html
- S3 performance guidelines: https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html
- SageMaker training data access (input modes): https://docs.aws.amazon.com/sagemaker/latest/dg/model-access-training-data.html
- XGBoost algorithm input/output: https://docs.aws.amazon.com/sagemaker/latest/dg/xgboost.html
- Common data formats for built-in algorithms: https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-algo-common-data-formats.html
- Amazon FSx for Lustre: https://docs.aws.amazon.com/fsx/latest/LustreGuide/what-is.html
- Athena performance tuning (columnar formats, partitions): https://docs.aws.amazon.com/athena/latest/ug/performance-tuning.html
- Firehose record format conversion: https://docs.aws.amazon.com/firehose/latest/dev/record-format-conversion.html
