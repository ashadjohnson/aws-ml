# D1-L03-LAB · Build a data lake catalog - Glue-style schema inference, partitions and Athena cost

Accompanies lesson **D1-L03** (data lakes with AWS Glue and Amazon Athena). Steps 1-3 run locally on synthetic data. Steps 4-5 are optional, use Terraform [Advanced], and create a small, cheap data lake in your own account only after you confirm.

## Objectives

- Build a partitioned Parquet data lake layout (region / signup_month)
- Write a local "crawler" that infers a Glue table schema and partitions and emits Athena DDL
- Run SQL-style EDA with pandas and compute bytes scanned and Athena cost with and without pruning
- Optionally deploy S3 + Glue database + crawler + Athena workgroup (with a scan cutoff) with Terraform and query it

## Prerequisites

- Lesson D1-L03
- Optional AWS steps: Terraform >= 1.5 and AWS credentials

## Packages

`pandas`, `pyarrow`, `terraform (optional)`

## AWS permissions (optional AWS steps only)

- s3:CreateBucket, s3:PutObject, s3:GetObject, s3:ListBucket, s3:DeleteObject, s3:DeleteBucket, s3:Put*Configuration
- glue:CreateDatabase, glue:CreateCrawler, glue:StartCrawler, glue:GetCrawler, glue:GetTable(s), glue:Delete*
- iam:CreateRole, iam:PutRolePolicy, iam:AttachRolePolicy, iam:PassRole, iam:DeleteRole* (crawler role)
- athena:CreateWorkGroup, athena:StartQueryExecution, athena:GetQueryExecution, athena:GetQueryResults, athena:DeleteWorkGroup

## Files

| File | Purpose |
|---|---|
| `src/build_lake.py` | Step 1: Hive-partitioned Parquet under `output/lake/churn/region=*/signup_month=*/` |
| `src/catalog_builder.py` | Step 2: local crawler -> `output/glue_table.json` (Glue CreateTable shape) and `output/athena_ddl.sql` |
| `src/eda_queries.py` | Step 3: SQL-style EDA and bytes-scanned/cost table -> `output/athena_scan_report.json` |
| `terraform/main.tf` | S3 bucket (SSE-KMS, Block Public Access), Glue database, crawler + IAM role, Athena workgroup with 100 MB scan cutoff |
| `src/deploy_aws.py` | Step 4: terraform apply, upload, run crawler, print the Glue table |
| `src/athena_query.py` | Step 5: run unpruned and pruned queries and print DataScannedInBytes |
| `src/destroy_aws.py` | AWS cleanup: terraform destroy |
| `validate.py` | Checks outputs |

## Configuration

Terraform variables `region` and `prefix` come from `aws-ml-course config` (`aws_region`, `resource_prefix`). Resources are tagged `Project=mla-academy`, `ManagedBy=aws-ml-course`.

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Build the partitioned data lake | `python src/build_lake.py` | local |
| 2 | Run the local crawler (schema + partitions + Athena DDL) | `python src/catalog_builder.py output/lake/churn --table churn --database mla_lake` | local |
| 3 | SQL-style EDA and Athena cost simulation | `python src/eda_queries.py` | local |
| 4 | Deploy S3, Glue database/crawler and Athena workgroup with Terraform, upload data, run the crawler | `python src/deploy_aws.py` | AWS, billable |
| 5 | Query the table with Athena (workgroup enforces a 100 MB scan cutoff) | `python src/athena_query.py` | AWS |

## Run it

```bash
aws-ml-course lab D1-L03-LAB                 # overview
aws-ml-course lab run D1-L03-LAB             # local steps
aws-ml-course lab run D1-L03-LAB --step 2    # one step
aws-ml-course lab validate D1-L03-LAB
aws-ml-course lab run D1-L03-LAB --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

The local crawler mirrors what a Glue crawler does: it reads Parquet footers for column types, maps Arrow types to Glue/Hive types (`int64` -> `bigint`, `double` -> `double`, timestamps -> `timestamp`), treats `key=value` folders as partition keys, and refuses inconsistent layouts (a real crawler would create several tables). The DDL ends with `MSCK REPAIR TABLE`, which loads Hive-style partitions; partition projection is the alternative for very many partitions.

## Expected output

output/glue_table.json with 10 columns, 2 partition keys (region, signup_month) and ~90 partitions.
output/athena_ddl.sql with CREATE EXTERNAL TABLE ... PARTITIONED BY ... STORED AS PARQUET.
Partition-pruned queries scan a small fraction of the bytes of unpruned ones.

## Validation

`aws-ml-course lab validate D1-L03-LAB` runs `python validate.py`, which checks:

- the lake uses `region=/signup_month=` folders
- partition keys are detected and not duplicated as columns
- numeric and timestamp types are inferred correctly
- the DDL declares partitions and Parquet
- a pruned, projected query scans < 5% of `SELECT *`

## Exercises

1. Add a CSV file with an extra column under one partition and rerun the crawler. What should a schema-change policy do?
2. Change the partition order to `signup_month/region`. Which queries prune better?
3. Rewrite the DDL to use partition projection (`projection.enabled`) instead of `MSCK REPAIR TABLE`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No Parquet files under ...` | Run step 1 first |
| `Inconsistent partition layout` | Delete `output/lake` and rerun step 1 |
| Terraform not installed | Install Terraform or skip steps 4-5; they are optional |
| Athena query `FAILED` with bytes scanned limit | Expected for queries above the workgroup cutoff; add partition filters |
| Crawler created no table | Check the crawler role can read `curated/` and the KMS key policy allows Glue |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D1-L03-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D1-L03-LAB         # local: python -m aws_ml_course.labkit clean terraform/.terraform terraform/terraform.tfstate terraform/terraform.tfstate.backup terraform/.terraform.lock.hcl
aws-ml-course lab cleanup D1-L03-LAB --aws   # AWS: deletes what the AWS steps created (type 'delete')
```

**Cost:** local steps are free. AWS steps: one crawler run (~$0.07 with the 10-minute minimum), a few Athena queries under the 10 MB minimum (~$0.0001 each), a few MB in S3. Run the AWS cleanup when finished.
