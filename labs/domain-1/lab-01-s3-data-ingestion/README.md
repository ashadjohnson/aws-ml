# D1-L01-LAB · Ingest and store ML data

Accompanies lessons **D1-L01** (data formats and storage) and **D1-L02**
(batch and streaming ingestion). Everything except step 5 runs locally on
synthetic data and costs nothing.

## Objectives

- Generate a realistic churn dataset (missing values, duplicates, outliers).
- Convert CSV to Snappy Parquet partitioned by `signup_month` (Hive-style
  `signup_month=YYYY-MM/` folders, which Glue and Athena understand).
- Measure what Athena would scan for a full scan, column projection and
  partition pruning.
- See how Amazon Data Firehose buffering hints (size/time) change the number
  and size of objects written to S3.
- *(Optional)* create an S3 bucket with SSE-KMS, Bucket Key, versioning and
  Block Public Access, upload the dataset, and verify encryption headers.

## Prerequisites and packages

`uv sync` (pandas, pyarrow, numpy). For step 5: AWS credentials in your
default chain or `aws-ml-course config set aws_profile <name>`, with the S3
permissions listed by `aws-ml-course lab D1-L01-LAB`.

## Files

| File | Purpose |
|---|---|
| `src/generate_data.py` | Step 1: writes `output/churn.csv` |
| `src/convert_to_parquet.py` | Step 2: writes `output/parquet/churn/signup_month=*/` and `output/conversion_report.json` |
| `src/benchmark_reads.py` | Step 3: writes `output/read_benchmark.json` |
| `src/simulate_stream.py` | Step 4: Firehose-style buffering into `output/stream/<tag>/year=/month=/day=/hour=/` |
| `src/upload_s3.py` | Step 5 (AWS): encrypted, versioned bucket + upload |
| `src/cleanup_aws.py` | Deletes the bucket and all object versions (asks you to type `delete`) |
| `validate.py` | Checks the outputs |

## Run it

```bash
aws-ml-course lab run D1-L01-LAB            # local steps 1-4
aws-ml-course lab validate D1-L01-LAB
aws-ml-course lab run D1-L01-LAB --aws      # adds step 5 after you type 'yes'
```

Run any script directly from this directory, for example
`python src/simulate_stream.py --buffer-seconds 60 --buffer-mb 1 --tag small`.

## Expected output

- CSV ≈ 0.33 MB → single Parquet file ≈ 70% smaller. Partitioned into ~23
  monthly folders, the total shrinks much less because every tiny file carries
  its own footer and schema: the small-files problem in miniature.
- Projection + pruning reads a few percent of the full-scan bytes.
- The 60 s / 1 MB buffer writes many more, smaller files than 300 s / 5 MB.
  At 20–32 events/s and ~220 bytes/event the time threshold fires first;
  raise `--events-per-second 400` to see size-triggered flushes.

## Exercises

1. Partition by `region` instead of `signup_month`. Which queries benefit?
2. Rerun step 4 with `--events-per-second 400`. What triggers flushes now?
3. Change compression to `gzip` in `convert_to_parquet.py` and compare size
   and read time.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: pyarrow` | Run `uv sync` in the repository root |
| `FileNotFoundError: output/churn.csv` | Run step 1 first (`aws-ml-course lab run D1-L01-LAB --step 1`) |
| Step 5 `AccessDenied` | Your identity needs the S3 permissions listed above |
| Step 5 `BucketAlreadyExists` | Bucket names are global; change `resource_prefix` with `aws-ml-course config set resource_prefix <name>` |
| "Refusing to call AWS without confirmation" | Run step 5 through `aws-ml-course lab run D1-L01-LAB --aws` |

## Cleanup

```bash
aws-ml-course lab cleanup D1-L01-LAB          # removes output/
aws-ml-course lab cleanup D1-L01-LAB --aws    # deletes the S3 bucket (type 'delete')
```

Cost of step 5: a few MB in S3 Standard plus a handful of requests, well
under $0.01, and nothing once the bucket is deleted.
