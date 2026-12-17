# P1 · ML Data Engineering Pipeline - ingest, validate, catalog, label and prepare fraud data

Capstone 1 builds the data side of a fraud-detection system end to end: raw events land in S3, every delivery is validated before anyone trusts it, a Glue-style job turns the good files into a deduplicated, partitioned Parquet table with a catalog entry, five annotators' labels are consolidated into a trustworthy label set, and a SageMaker Processing script produces time-split, model-ready datasets for Capstone 2. Every stage runs locally with the same code that runs in AWS; the [Advanced] steps deploy the lake with Terraform and run the processing script as a real SageMaker Processing job.

## Architecture

```mermaid
flowchart LR
  P[Producers] -->|JSON Lines| RAW[(S3 raw/)]
  RAW -- Object Created --> L[Lambda validator]
  L -->|valid| VAL[(S3 validated/)]
  L -->|invalid + reason| Q[(S3 quarantine/)]
  VAL --> ETL[Glue ETL job\nbookmark, dedupe, types]
  ETL --> CUR[(S3 curated/\nParquet by month)]
  ETL --> CAT[Glue Data Catalog\npartition projection]
  CAT --> ATH[Athena\n100 MB cutoff]
  CUR --> GT[Ground Truth-style labeling\n5 annotators + gold set]
  GT --> LBL[(consolidated labels\n+ review queue)]
  CUR --> PROC[SageMaker Processing\nfeatures + time split]
  PROC --> DS[(train / validation / test\nmanifest, data quality)]
```

## Objectives

- Land raw event files and validate every delivery with a Lambda handler that quarantines bad files
- Run a Glue-style ETL job with a bookmark that deduplicates, types and partitions data as Parquet
- Publish the table to the Glue Data Catalog with partition projection and query it the Athena way
- Consolidate labels from five annotators with majority and accuracy-weighted voting; measure agreement with Cohen's kappa
- Produce time-split, model-ready datasets with a SageMaker Processing script, a manifest and data-quality checks
- [Advanced] Deploy the same pipeline to AWS with Terraform and run the processing script as a SageMaker Processing job

## Prerequisites

- Domain 1 lessons (D1-L01 to D1-L09) and labs D1-L01-LAB, D1-L03-LAB, D1-L04-LAB
- Optional AWS steps: Terraform >= 1.5, AWS credentials, MLA_SAGEMAKER_ROLE_ARN and the sagemaker extra for step 7

## Packages

`pandas`, `pyarrow`, `numpy`, `boto3 (AWS steps)`, `sagemaker (step 7)`, `terraform (AWS steps)`

## AWS permissions (optional AWS steps only)

- s3:CreateBucket, s3:PutObject, s3:GetObject, s3:ListBucket, s3:DeleteObject, s3:DeleteBucket, s3:PutBucketNotification and bucket configuration
- lambda:CreateFunction, lambda:AddPermission, lambda:DeleteFunction; iam:CreateRole, iam:PutRolePolicy, iam:PassRole, iam:DeleteRole*
- glue:CreateDatabase, glue:CreateTable, glue:UpdateTable, glue:DeleteDatabase; athena:CreateWorkGroup, athena:StartQueryExecution, athena:GetQuery*
- sagemaker:CreateProcessingJob, sagemaker:DescribeProcessingJob (step 7)

## Files

| File | Purpose |
|---|---|
| `src/generate_raw.py` | Lands 90 daily JSON Lines files (20,150 events incl. 150 duplicates) and two broken deliveries |
| `src/lambda_validate.py` | Lambda handler for S3 events: schema/type/range checks, validated/ vs quarantine/ (+ LocalS3 for local runs) |
| `src/etl_job.py` | Glue-style ETL with a bookmark: dedupe, typed schema, Parquet partitioned by month, Glue table JSON, Athena DDL |
| `src/query_curated.py` | Athena-style scans showing partition and column pruning; fraud rate by merchant |
| `src/label_quality.py` | Five annotators, gold set, majority vs accuracy-weighted vote, Cohen's kappa, low-margin review routing |
| `src/processing_features.py` | SageMaker Processing script (runs unchanged in AWS): features, time-based split, manifest, data quality |
| `terraform/main.tf` | [Advanced] S3 lake (SSE-KMS, Block Public Access), Lambda + S3 trigger, Glue database, Athena workgroup |
| `src/deploy_aws.py, src/processing_aws.py, src/destroy_aws.py` | [AWS] deploy + upload + catalog + Athena query; Processing job (billable); destroy |
| `validate.py` | 17 checks across all stages |

## Configuration

Local paths live under `output/s3/local-bucket/` (raw, validated, quarantine, curated). AWS steps use `AWS_REGION`, `MLA_RESOURCE_PREFIX`, and `MLA_SAGEMAKER_ROLE_ARN` (step 7). Step 7 needs `uv sync --extra sagemaker`.

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Land 90 days of raw JSON Lines events (with duplicates and two broken deliveries) | `python src/generate_raw.py` | local |
| 2 | Validate every raw file with the Lambda handler (local S3 events) | `python src/lambda_validate.py` | local |
| 3 | Glue-style ETL to partitioned Parquet + catalog, then Athena-style queries | `python src/etl_job.py && python src/query_curated.py` | local |
| 4 | Label quality - five annotators, majority vs weighted vote, Cohen's kappa, review routing | `python src/label_quality.py` | local |
| 5 | SageMaker Processing script - features, time-based split, manifest, data quality | `python src/processing_features.py` | local |
| 6 | [Advanced] Deploy the lake with Terraform, land files in S3, create the Glue table, query with Athena | `python src/deploy_aws.py` | AWS |
| 7 | Run the processing script as a SageMaker Processing job | `python src/processing_aws.py` | AWS, billable |

## Run it

```bash
aws-ml-course project P1                 # overview
aws-ml-course project run P1             # local steps
aws-ml-course project run P1 --step 2    # one step
aws-ml-course project validate P1
aws-ml-course project run P1 --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

1. **Land and validate.** Producers deliver one file per day. Two deliveries are broken: a truncated file and a file with a renamed column and negative amounts. The Lambda handler rejects each with a reason instead of letting it poison the table. In AWS the same handler runs on every Object Created event under raw/.
2. **ETL.** The job reads only files it has not seen (bookmark), removes the 150 at-least-once duplicates by transaction_id, applies an explicit schema and writes Snappy Parquet partitioned by month: about 88% smaller than JSON. Monthly partitions avoid the small-files problem that daily partitions of 220 rows would create. Run step 3 twice: the second run reports no new files.
3. **Query.** A partition filter plus two columns reads ~8% of a full scan, which is what Athena would bill.
4. **Labels.** Two of the five annotators are careless. Majority vote already beats every individual; weighting by accuracy on a 100-item gold set does better, and Cohen's kappa exposes the careless pair (kappa ~0.2 with everyone). Only low-margin items (~33) go to expert review, and they contain most remaining errors. This is the Ground Truth pattern: consolidation + gold data + human review where it matters.
5. **Model-ready data.** The processing script uses a chronological split (train: first 70 days, validation: 10, test: last 10), writes XGBoost-format CSV (label first, no header), and a manifest with row counts, fraud rates and file hashes so Capstone 2 can prove which data it trained on.

Exam angles covered: Firehose/S3 landing zones, Lambda S3 triggers, Glue jobs and bookmarks, Data Catalog and partition projection, Athena cost controls, Ground Truth consolidation and A2I-style review, SageMaker Processing input/output contract, time-based splits and leakage.

## Expected output

92 raw files: 90 validated, 2 quarantined (truncated JSON; schema drift).
ETL: 20,150 rows in, 150 duplicates removed, 3 monthly partitions, Parquet ~88% smaller than JSON.
Pruned query reads ~8% of a full scan; electronics has the highest fraud rate.
Labels: weighted vote ~0.98 accuracy vs majority ~0.97 and best single annotator ~0.94; ~33 items routed to review.
Processing: train/validation/test CSVs (label first, no header), time-ordered with no ID overlap.

## Validation

`aws-ml-course project validate P1` runs `python validate.py`, which checks:

- Exactly the two broken deliveries are quarantined
- 150 duplicates removed, 20,000 rows curated, Parquet under 30% of raw size, Athena DDL written
- Pruned query reads under 20% of a full scan
- Weighted vote is at least as accurate as majority vote and the best single annotator; under 20% of items go to review
- Train/validation/test exist, are time-ordered with no ID overlap, and use the XGBoost CSV format

## Exercises

1. Add a third broken delivery (an amount stored as a string) and confirm the validator quarantines it with a type error.
2. Change the ETL partitioning to daily and compare file counts and query bytes. When would daily partitions be the right choice?
3. Replace the accuracy weights with per-class weights (fraud recall vs legit accuracy). Does weighted voting improve fraud recall?
4. Convert src/etl_job.py into an AWS Glue PySpark job with job bookmarks and run it on the validated/ prefix after the AWS deployment.

## Troubleshooting

| Problem | Fix |
|---|---|
| Step 3 prints `bookmark: no new files to process` | Expected on a rerun. Run the cleanup to reprocess from scratch |
| Validation fails on duplicates or row counts | Run all steps from a clean state: `aws-ml-course project cleanup P1` then `project run P1` |
| Lambda in AWS does not quarantine files | Check the bucket notification (prefix raw/, suffix .jsonl) and the function's CloudWatch logs |
| Athena query fails with a bytes-scanned error | The workgroup enforces a 100 MB cutoff; filter on month or select fewer columns |
| `Install the SageMaker SDK` | Run `uv sync --extra sagemaker` before step 7 |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course project run P1 --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course project cleanup P1         # local: python -m aws_ml_course.labkit clean terraform/.terraform terraform/.build terraform/terraform.tfstate terraform/terraform.tfstate.backup terraform/.terraform.lock.hcl
aws-ml-course project cleanup P1 --aws   # AWS: deletes what the AWS steps created (type 'delete')
```

**Cost:** Local steps are free. The deployed lake costs effectively nothing while idle; uploading ~5 MB, a few Lambda invocations and one Athena query cost cents. Step 7 runs one ml.m5.large Processing job for about 3 minutes (~$0.02). Destroy everything with `aws-ml-course project cleanup P1 --aws`.
