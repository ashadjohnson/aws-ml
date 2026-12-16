# D1-L02 · Batch and Streaming Data Ingestion

> **Domain 1 · Task 1.1 Collect and store data** · ~60 minutes · Related lab: `D1-L01-LAB`, Project P1
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

Models are only as fresh as the data that reaches them. Ingestion is the set
of mechanisms that move data from where it is produced (applications,
databases, devices, partners) into storage your ML pipeline can use. AWS
offers two broad patterns: **batch** (periodic bulk transfer: AWS Glue jobs,
AWS DataSync, AWS DMS full loads, Redshift `UNLOAD`, S3 batch uploads) and
**streaming** (continuous records: Amazon Kinesis Data Streams, Amazon Data
Firehose, Amazon Managed Streaming for Apache Kafka (MSK), Amazon Managed
Service for Apache Flink, AWS Lambda consumers).

The exam repeatedly asks you to pick the *least operational overhead* service
that meets a latency requirement. This lesson gives you the decision rules.

## 2. Learning objectives

1. Distinguish batch, micro-batch and real-time ingestion and map each to
   AWS services.
2. Explain Kinesis Data Streams shards, partition keys, retention and
   consumer models (shared vs enhanced fan-out).
3. Configure Amazon Data Firehose to buffer, transform (Lambda) and convert
   records (JSON → Parquet) into S3.
4. Choose between Kinesis Data Streams, Firehose, MSK and Managed Service for
   Apache Flink for a given requirement.
5. Trigger processing from S3 events with AWS Lambda and Amazon EventBridge,
   and troubleshoot throughput/capacity problems.

## 3. Technical foundations

**Latency budget.** Batch ingestion tolerates minutes to days of delay and
optimises cost per GB. Streaming targets seconds or less and optimises
freshness. *Near real-time* (Firehose's 0–900 s buffering) sits between.

**Ordering and partitioning.** Streams preserve order only *within a
partition* (Kinesis shard, Kafka partition). Records with the same partition
key (for example `customer_id`) land in the same shard, so per-customer order
is preserved. A skewed key ("hot partition") overloads one shard.

**Delivery semantics.** Kinesis and Kafka provide *at-least-once* delivery;
consumers must be idempotent (dedupe on an event ID). Firehose may deliver
duplicates on retry, so downstream ETL should deduplicate.

**Back-pressure and capacity.** Every streaming system has throughput limits.
A Kinesis shard accepts 1 MB/s or 1,000 records/s of writes and serves
2 MB/s of reads (shared across standard consumers). Exceeding limits causes
`ProvisionedThroughputExceededException`; on-demand capacity mode scales
automatically.

## 4. Detailed explanations

### Streaming services compared

| Service | What it is | Latency | Operations | Choose when |
|---|---|---|---|---|
| **Kinesis Data Streams** | Durable, ordered, replayable stream (shards), 24 h–365 d retention | ~70–200 ms | Low (on-demand mode) or shard management | Multiple consumers, replay, custom processing |
| **Amazon Data Firehose** | Fully managed delivery to S3, Redshift, OpenSearch, Splunk, HTTP | Buffered (seconds–minutes) | None (serverless) | "Land streaming data in S3/Redshift with no code" |
| **Amazon MSK** | Managed Apache Kafka (provisioned or serverless) | ms | Medium | Existing Kafka apps/ecosystem, Kafka APIs required |
| **Managed Service for Apache Flink** | Managed Flink for stateful stream processing (windows, joins) | ms–s | Low–medium | Real-time aggregations/feature computation, anomaly detection on streams |
| **AWS Lambda** (stream consumer) | Event source mapping polls Kinesis/MSK/SQS | ~s | None | Lightweight per-record transforms, enrichment, writing to Feature Store |

### Amazon Data Firehose in depth

Firehose receives records (directly, from Kinesis Data Streams or MSK),
**buffers** by size (1–128 MiB) and interval (0–900 s), optionally invokes a
**Lambda transformation** (records in, records out with `result: Ok |
Dropped | ProcessingFailed`), optionally performs **record format
conversion** (JSON → Parquet/ORC using a Glue Data Catalog table schema),
supports **dynamic partitioning** (S3 prefixes derived from record fields such
as `customer_region`), compresses, encrypts and writes to the destination.
Failed records go to an S3 error prefix. Firehose cannot be replayed — if you
need replay, put Kinesis Data Streams in front.

### Batch ingestion services

- **AWS DataSync:** online transfer from NFS/SMB/HDFS/object stores to S3,
  EFS or FSx with scheduling, integrity verification and bandwidth limits.
- **AWS Database Migration Service (DMS):** full load plus change data capture
  (CDC) from databases into S3 (Parquet or CSV).
- **AWS Glue jobs / connections:** JDBC extraction, scheduled Spark ETL.
- **Amazon Redshift `UNLOAD`:** export query results to S3 as Parquet.
- **AWS Snowball / Snow Family:** offline bulk transfer of tens of TB+ when
  network transfer is impractical.
- **Amazon AppFlow:** SaaS sources (Salesforce, ServiceNow) to S3 on a
  schedule or event.

### Event-driven glue

S3 can notify **Lambda**, **SQS**, **SNS** or **EventBridge** when objects are
created. EventBridge rules match patterns (bucket, prefix, suffix) and start
Step Functions, SageMaker Pipelines or Lambda — the basis for "process each
new file as it lands" and automated retraining triggers (Domain 3).

### Ingesting into SageMaker Feature Store

Streaming features (for example "transactions in the last 10 minutes") are
computed by Flink or Lambda and written with `PutRecord` to a feature group's
**online store** (low-latency reads at inference); Feature Store
automatically replicates to the **offline store** in S3 for training.

## 5. AWS service architecture

```
 Producers ──PutRecords──► Kinesis Data Streams (shards, 7-day retention)
                               │                │                     │
                               │ (EFO consumer) │ (source)            │ (event source mapping)
                               ▼                ▼                     ▼
                Managed Flink (windows)   Data Firehose ──► S3 (Parquet, dt=…)   Lambda ──► Feature Store
                       │                     │ Lambda transform                          online store
                       ▼                     └► Glue table schema (format conversion)
                 Feature Store / alerts
```

IAM: producers need `kinesis:PutRecord(s)`; Firehose's role needs
`kinesis:GetRecords`, `s3:PutObject`, `glue:GetTable*` (for conversion),
`lambda:InvokeFunction`, and `kms:GenerateDataKey` for encrypted buckets.

## 6. Python implementation

Producer with batching, partition keys and retry of throttled records:

```python
import json, time, uuid, boto3

kinesis = boto3.client("kinesis")
STREAM = "mla-academy-clickstream"

def put_events(events: list[dict]) -> None:
    records = [
        {"Data": json.dumps(e).encode(), "PartitionKey": e["customer_id"]}
        for e in events
    ]
    for attempt in range(5):
        resp = kinesis.put_records(StreamName=STREAM, Records=records)
        if resp["FailedRecordCount"] == 0:
            return
        # Retry only the failed records (throttling is reported per record).
        records = [r for r, res in zip(records, resp["Records"]) if "ErrorCode" in res]
        time.sleep(2 ** attempt * 0.1)  # exponential backoff
    raise RuntimeError(f"{len(records)} records failed after retries")

put_events([{"event_id": str(uuid.uuid4()), "customer_id": "C100001", "action": "view"}])
```

Why: `put_records` is not all-or-nothing — some records can fail while others
succeed, so you must inspect `FailedRecordCount`. Using `customer_id` as the
partition key keeps a customer's events ordered.

Firehose transformation Lambda (drops bot traffic, adds a field):

```python
import base64, json

def handler(event, context):
    output = []
    for rec in event["records"]:
        payload = json.loads(base64.b64decode(rec["data"]))
        if payload.get("user_agent", "").startswith("bot"):
            output.append({"recordId": rec["recordId"], "result": "Dropped", "data": rec["data"]})
            continue
        payload["ingest_source"] = "firehose"
        data = base64.b64encode((json.dumps(payload) + "\n").encode()).decode()
        output.append({"recordId": rec["recordId"], "result": "Ok", "data": data})
    return {"records": output}
```

The newline matters: without it, records concatenate into one JSON blob in S3.

## 7. AWS CLI implementation

```bash
# On-demand stream (no shard planning; billed per GB + stream-hour)
aws kinesis create-stream --stream-name mla-academy-clickstream \
  --stream-mode-details StreamMode=ON_DEMAND
aws kinesis describe-stream-summary --stream-name mla-academy-clickstream

# Put one record and read it back
aws kinesis put-record --stream-name mla-academy-clickstream \
  --partition-key C100001 --cli-binary-format raw-in-base64-out \
  --data '{"customer_id":"C100001","action":"view"}'
SHARD_IT=$(aws kinesis get-shard-iterator --stream-name mla-academy-clickstream \
  --shard-id shardId-000000000000 --shard-iterator-type TRIM_HORIZON --query ShardIterator --output text)
aws kinesis get-records --shard-iterator "$SHARD_IT" --limit 5

# Monitor throttling
aws cloudwatch get-metric-statistics --namespace AWS/Kinesis \
  --metric-name WriteProvisionedThroughputExceeded --dimensions Name=StreamName,Value=mla-academy-clickstream \
  --start-time "$(date -u -d '-1 hour' +%FT%TZ)" --end-time "$(date -u +%FT%TZ)" --period 300 --statistics Sum

# CLEAN UP (streams bill per hour)
aws kinesis delete-stream --stream-name mla-academy-clickstream
```

## 8. Architecture diagram

```mermaid
flowchart LR
  APP[Web & mobile apps] -->|PutRecords| KDS[Kinesis Data Streams]
  IOT[Devices] -->|MQTT via AWS IoT Core rule| KDS
  KDS --> FH[Data Firehose<br/>buffer + Lambda transform<br/>JSON to Parquet]
  FH --> S3[(S3 raw/clickstream/dt=...)]
  KDS --> FL[Managed Service for Apache Flink<br/>10-min windows]
  FL --> FS[(Feature Store online)]
  DB[(Aurora MySQL)] -->|DMS CDC| S3
  S3 -->|Object Created| EB[EventBridge rule] --> SF[Step Functions / SageMaker Pipeline]
```

## 9. Practical engineering scenario

A fraud team needs features such as "number of card transactions in the last
5 minutes" available at inference time within seconds, plus a full history in
S3 for weekly retraining. Transactions are produced at 3,000 events/s with
bursts to 10,000.

**Design.** Producers write to **Kinesis Data Streams (on-demand)** keyed by
`card_id`. **Managed Service for Apache Flink** computes sliding-window
aggregates and writes them to a **Feature Store online** feature group.
**Firehose** consumes the same stream and lands Parquet in S3 partitioned by
hour for the offline training set. Why not Firehose alone? It cannot compute
windowed aggregates or provide replay. Why not MSK? No existing Kafka
investment, and Kinesis has lower operational overhead.

## 10. Hands-on lab

Ingestion is exercised in `D1-L01-LAB` (local CSV → Parquet landing zone,
optional encrypted S3 upload) and end-to-end in **Project P1** (S3 event →
Lambda validation → Glue → Athena). Local exercise for this lesson:

1. Open `labs/domain-1/lab-01-s3-data-ingestion/src/` and read
   `simulate_stream.py`, which batches synthetic events into time-partitioned
   JSON Lines files the way Firehose buffers by size/time.
2. Run `python src/simulate_stream.py --buffer-seconds 60 --buffer-mb 1` and
   compare the files produced with different buffer settings.

## 11. Common mistakes

- Choosing Kinesis Data Streams when the requirement is simply "deliver to S3
  with minimal management" (Firehose is the answer).
- Choosing Firehose when consumers need **replay** or **sub-second** latency.
- Low-cardinality partition keys (for example `country`) creating hot shards.
- Ignoring partial failures in `PutRecords`.
- Forgetting the trailing newline in Firehose transforms, producing invalid
  JSON Lines.
- Using Lambda for heavy stateful window aggregations that belong in Flink.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ProvisionedThroughputExceededException` | Shard write limit or hot key | On-demand mode, more shards, better partition key, retries with backoff |
| Consumers fall behind (`GetRecords.IteratorAgeMilliseconds` rising) | Too few consumers or slow processing | Enhanced fan-out, increase Lambda parallelization factor, scale Flink KPUs |
| Firehose delivers to `errors/` prefix | Format conversion schema mismatch or Lambda failures | Fix Glue table schema; check Lambda logs; validate record JSON |
| Many tiny S3 files | Low buffer size/interval | Increase buffer hints; compact with Glue |
| Duplicate records downstream | At-least-once delivery + retries | Idempotent writes keyed on `event_id` |

## 13. Certification examination questions

**Q1.** A company wants to capture clickstream events and store them in S3 as
Parquet with the LEAST operational overhead. Latency of a few minutes is
acceptable. What should an ML engineer use?

A. Kinesis Data Streams with a custom consumer on EC2 that writes Parquet.
B. Amazon Data Firehose with record format conversion to Parquet.
C. Amazon MSK with Kafka Connect S3 sink.
D. AWS Glue streaming ETL job writing to S3.

<details><summary>Answer</summary>

**B.** Firehose is serverless, buffers for minutes, and converts JSON to
Parquet natively using a Glue table schema. A and C require managing
consumers/connectors; D works but has more configuration and cost than needed.
</details>

**Q2.** A Kinesis producer receives `ProvisionedThroughputExceededException`
for one shard while others are idle. What is the MOST likely cause?

A. Retention period too short.
B. A low-cardinality partition key concentrating writes on one shard.
C. Missing KMS permissions.
D. Enhanced fan-out is disabled.

<details><summary>Answer</summary>

**B.** Records with the same partition key map to the same shard; a skewed key
creates a hot shard. Retention (A), KMS (C) and enhanced fan-out (D, a read-side
feature) don't cause write throttling on one shard.
</details>

**Q3 (multiple response — choose 2).** Which services can compute rolling
aggregate features on a stream for low-latency online inference?

A. Amazon Managed Service for Apache Flink
B. Amazon Data Firehose
C. AWS Lambda consuming Kinesis with a tumbling window
D. AWS DataSync
E. Amazon S3 Lifecycle

<details><summary>Answer</summary>

**A and C.** Flink provides stateful windows; Lambda supports tumbling-window
aggregation for Kinesis/DynamoDB streams (up to 15 minutes). Firehose only
delivers; DataSync is batch transfer; Lifecycle manages storage classes.
</details>

## 14. Knowledge assessment

1. Why put Kinesis Data Streams in front of Firehose instead of sending
   directly to Firehose?
2. What does Firehose need to convert JSON to Parquet?
3. Name two batch ingestion services and their best use case.

<details><summary>Model answers</summary>

1. To enable multiple independent consumers and replay (retention), which
   Firehose alone does not provide.
2. A schema from an AWS Glue Data Catalog table, plus an IAM role allowing
   Glue table reads; input must be JSON.
3. AWS DataSync for file-system/object transfers on a schedule; AWS DMS for
   database full load + CDC into S3 (others: Glue JDBC jobs, Redshift UNLOAD,
   Snowball for offline bulk).
</details>

Interactive: `aws-ml-course quiz D1-L02`.

## 15. Key takeaways

- Firehose = managed delivery (buffer, transform, convert, partition);
  Kinesis Data Streams = durable, replayable, multi-consumer stream.
- Flink for stateful real-time features; Lambda for light per-record work.
- Partition keys determine ordering and hot-shard risk.
- Batch: DataSync (files), DMS (databases + CDC), Glue (ETL), Snowball
  (offline bulk).
- Design consumers for at-least-once delivery.

## 16. Official documentation and references

- Kinesis Data Streams: https://docs.aws.amazon.com/streams/latest/dev/introduction.html
- Amazon Data Firehose: https://docs.aws.amazon.com/firehose/latest/dev/what-is-this-service.html
- Firehose dynamic partitioning: https://docs.aws.amazon.com/firehose/latest/dev/dynamic-partitioning.html
- Managed Service for Apache Flink: https://docs.aws.amazon.com/managed-flink/latest/java/what-is.html
- Amazon MSK: https://docs.aws.amazon.com/msk/latest/developerguide/what-is-msk.html
- Lambda with Kinesis: https://docs.aws.amazon.com/lambda/latest/dg/with-kinesis.html
- AWS DataSync: https://docs.aws.amazon.com/datasync/latest/userguide/what-is-datasync.html
- Feature Store ingestion: https://docs.aws.amazon.com/sagemaker/latest/dg/feature-store-ingest-data.html
