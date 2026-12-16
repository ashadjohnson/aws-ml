# Lesson 1 lab: choose a storage format with evidence

**Exam tasks:** 1.1 (ingest and store data). **Cost:** under $0.05 total (S3 storage for a few days
plus Athena scans of roughly 400 MB at $5/TB). **Time:** about 30 minutes.

## Scenario

StreamCo's product team exports a daily event log as CSV. Analysts query it in Athena and the ML
team will train on it. The bill and query latency are growing. You must show, with measurements,
which storage layout to standardize on.

## Steps

```bash
cd labs/lesson01_ingest_store
pip install -r ../../requirements-lab01.txt      # if you skipped the full requirements

python generate.py --rows 1000000                # 1. raw CSV + JSON Lines locally
python convert.py                                # 2. gzip CSV + partitioned Parquet, size table
BUCKET=$(aws cloudformation describe-stacks --stack-name mla-lab-bootstrap \
  --query "Stacks[0].Outputs[?OutputKey=='BucketName'].OutputValue" --output text)
python upload.py --bucket "$BUCKET"              # 3. upload all formats to s3://$BUCKET/lesson01/
python athena_compare.py --bucket "$BUCKET"      # 4. tables + bytes-scanned comparison
./cleanup.sh "$BUCKET"                           # 5. remove everything this lab created
```

Expected local sizes for 1,002,000 rows: CSV 86.7 MB, JSON Lines 211.9 MB, gzip CSV 15.5 MB,
Parquet (snappy, 90 daily partitions) 22.5 MB.

## Validate

* `aws s3 ls s3://$BUCKET/lesson01/parquet/ | head` shows `event_date=2026-01-01/` style prefixes.
* In the Athena console (workgroup `mla-lab`), `SELECT * FROM mla_lab.events_parquet LIMIT 10` works.
* `athena_compare.py` prints Parquet scanning a small fraction of CSV for Q2 and Q3, and near zero for Q1.
* `pytest` from the repo root passes without AWS credentials.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `AccessDenied` on upload | Your profile lacks `s3:PutObject` on the lab bucket, or you are in another Region than the stack. |
| Athena `HIVE_BAD_DATA` on the CSV table | A field contains a comma. Regenerate with the provided script, or switch the table to `OpenCSVSerde`. |
| Parquet table returns zero rows | `storage.location.template` path or `projection.event_date.range` does not match the S3 layout. |
| Query fails with "bytes scanned limit exceeded" | The workgroup's 1 GB guardrail fired. Check for a missing partition filter. |
| `Query exhausted resources` | Too many tiny files or a huge `ORDER BY`; compact files or add `LIMIT`. |
