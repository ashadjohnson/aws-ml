# D1-L03 · Data Lakes with AWS Glue, the Data Catalog, and Amazon Athena

> **Domain 1 · Tasks 1.1, 1.2** · ~75 minutes · Lab: `D1-L03-LAB`
> Exam scope: MLA-C02 and MLA-C01. Terraform content is **[Advanced]**.

## 1. Lesson overview

A data lake is S3 storage plus *metadata* that makes the data discoverable and
queryable. On AWS the metadata layer is the **AWS Glue Data Catalog**: a
Hive-compatible metastore of databases, tables, schemas and partitions used by
Athena, Glue ETL, EMR, Redshift Spectrum, SageMaker Data Wrangler and Lake
Formation. **Glue crawlers** infer schemas and partitions; **Glue ETL jobs**
(Spark or Python shell) transform data; **Amazon Athena** runs serverless SQL
directly on S3 for exploration and feature extraction; **AWS Lake Formation**
adds fine-grained (table/column/row) permissions.

ML engineers use this stack to explore data (EDA in SQL), build training
datasets reproducibly, and govern access to sensitive columns.

## 2. Learning objectives

1. Explain the Glue Data Catalog's objects and how other services use it.
2. Configure a Glue crawler and interpret its output (classifiers, partitions,
   schema change policy).
3. Write efficient Athena queries (partition pruning, CTAS to Parquet,
   workgroups with scan limits) and estimate cost.
4. Choose between Glue ETL, Athena CTAS, SageMaker Processing and EMR for a
   transformation.
5. Apply Lake Formation permissions to restrict PII columns.

## 3. Technical foundations

**Schema-on-read.** Unlike a warehouse that validates data at load time, a
data lake stores raw files and applies a schema when queried. The Catalog
holds that schema; the files are unchanged. Mismatches (a string in an `int`
column) surface as query errors or NULLs.

**Partitions.** A table's location `s3://bucket/curated/churn/` with
sub-folders `dt=2026-12-01/` lets engines prune folders. Partitions must be
*registered* in the Catalog (crawler, `MSCK REPAIR TABLE`, `ALTER TABLE ADD
PARTITION`, or *partition projection*, which computes partitions from table
properties without registering them).

**Athena pricing.** You pay per TB scanned (10 MB minimum per query). Columnar
formats, compression and partition pruning directly reduce cost. CTAS
(`CREATE TABLE AS SELECT`) writes results as new Parquet files — handy for
materialising a training set.

## 4. Detailed explanations

### Glue Data Catalog

- **Database** → logical namespace. **Table** → schema, location, format
  (SerDe), partition keys, table properties.
- **Crawlers** scan S3 (or JDBC, DynamoDB) paths, use **classifiers** (built-in
  for CSV/JSON/Parquet/Avro/ORC, or custom grok/JSON/XML) to infer schema, and
  create/update tables and partitions. **Schema change policy** decides
  whether to update the table, log, or deprecate on changes.
- **Incremental crawls** (`CRAWL_NEW_FOLDERS_ONLY`) or S3 event-based crawls
  reduce cost on large lakes.

### Glue ETL

- **Spark jobs** (Glue versions 4.0/5.0) scale with DPUs/workers (G.1X, G.2X…).
  **DynamicFrames** handle inconsistent schemas (`resolveChoice`), and
  **job bookmarks** track processed data so reruns process only new files.
- **Python shell jobs** run small pandas-scale tasks cheaply.
- **Glue Studio** gives a visual editor; **Glue DataBrew** offers 250+
  no-code transformations and data profiling for analysts.
- **Glue Data Quality** evaluates rules written in DQDL (for example
  `IsComplete "customer_id"`, `ColumnValues "age" between 18 and 100`) inside
  ETL jobs or on Catalog tables (covered in D1-L08).

### Athena for ML engineering

```sql
-- EDA: churn rate by plan, scanning one month only
SELECT plan, COUNT(*) AS customers, AVG(churned) AS churn_rate
FROM mla_academy.churn_curated
WHERE signup_month = '2025-06'
GROUP BY plan;

-- Materialise a training set as Parquet (CTAS)
CREATE TABLE mla_academy.churn_train
WITH (format = 'PARQUET', write_compression = 'SNAPPY',
      external_location = 's3://<bucket>/features/churn/v1/train/')
AS SELECT tenure_months, monthly_fee, usage_hours, support_calls, plan, churned
FROM mla_academy.churn_curated
WHERE signup_month < '2025-10';
```

**Workgroups** isolate teams, set per-query data-scan limits (a cost guard),
enforce result encryption and output location.

### Choosing a transformation engine

| Need | Best fit |
|---|---|
| SQL reshaping/aggregation of lake data, ad hoc | Athena (CTAS / INSERT INTO) |
| Scheduled Spark ETL at TB scale, catalog-integrated, incremental | Glue ETL with bookmarks |
| ML-specific preprocessing with scikit-learn/pandas/Spark, reproducible inside an ML pipeline | SageMaker Processing |
| Long-running, highly customised Spark/Hadoop clusters | Amazon EMR (on EC2, EKS or Serverless) |
| Visual, no-code cleaning by analysts | Glue DataBrew or SageMaker Data Wrangler |

### Lake Formation

Lake Formation registers S3 locations and grants `SELECT` on databases,
tables, **columns** and **rows** (data filters), plus tag-based access control
(LF-Tags). A data scientist can be granted the churn table *excluding* the
`email` column without creating a separate copy.

## 5. AWS service architecture

```
          ┌──────────── AWS Lake Formation (permissions: table/column/row, LF-Tags) ───────────┐
S3 raw/ ─► Glue crawler ─► Glue Data Catalog ◄─ Glue ETL job (Spark, bookmarks) ─► S3 curated/ │
          │                       ▲    ▲                                                        │
          │             Athena SQL     SageMaker Data Wrangler / Processing / Redshift Spectrum │
          └─────────────────────────────────────────────────────────────────────────────────────┘
```

IAM: the crawler role needs `glue:*` on catalog objects it manages,
`s3:GetObject`/`ListBucket` on source paths, and `kms:Decrypt` for encrypted
data. Athena users need `athena:StartQueryExecution`, `glue:GetTable*`,
`s3:GetObject` on data and `s3:PutObject` on the results location.

## 6. Python implementation

Start a crawler and run an Athena query with boto3, polling for completion:

```python
import time, boto3

glue = boto3.client("glue")
athena = boto3.client("athena")

glue.start_crawler(Name="mla-academy-churn-crawler")
while glue.get_crawler(Name="mla-academy-churn-crawler")["Crawler"]["State"] != "READY":
    time.sleep(10)

qid = athena.start_query_execution(
    QueryString="SELECT plan, AVG(churned) FROM churn GROUP BY plan",
    QueryExecutionContext={"Database": "mla_academy"},
    WorkGroup="mla-academy",           # enforces output location + scan limit
)["QueryExecutionId"]

while True:
    status = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]
    state = status["Status"]["State"]
    if state in {"SUCCEEDED", "FAILED", "CANCELLED"}:
        break
    time.sleep(1)
scanned = status["Statistics"]["DataScannedInBytes"]
print(state, f"{scanned / 1e6:.2f} MB scanned ≈ ${scanned / 1e12 * 5:.6f}")
rows = athena.get_query_results(QueryExecutionId=qid)["ResultSet"]["Rows"]
```

The lab's local mode reproduces the *crawler's* job without AWS: it reads
Parquet metadata with PyArrow, maps Arrow types to Glue/Hive types, discovers
`key=value` partitions, and emits a `CreateTable` request JSON and the
equivalent Athena DDL — so you understand exactly what the crawler writes.

## 7. AWS CLI implementation

```bash
aws glue create-database --database-input '{"Name":"mla_academy"}'
aws glue create-crawler --name mla-academy-churn-crawler \
  --role arn:aws:iam::<acct>:role/mla-academy-glue-crawler \
  --database-name mla_academy \
  --targets '{"S3Targets":[{"Path":"s3://<bucket>/curated/churn/"}]}' \
  --recrawl-policy RecrawlBehavior=CRAWL_NEW_FOLDERS_ONLY \
  --schema-change-policy UpdateBehavior=LOG,DeleteBehavior=LOG \
  --tags Project=mla-academy
aws glue start-crawler --name mla-academy-churn-crawler
aws glue get-table --database-name mla_academy --name churn --query 'Table.StorageDescriptor.Columns'
aws glue get-partitions --database-name mla_academy --table-name churn --max-items 5

aws athena create-work-group --name mla-academy --configuration \
  'ResultConfiguration={OutputLocation=s3://<bucket>/athena-results/},EnforceWorkGroupConfiguration=true,BytesScannedCutoffPerQuery=1073741824'
aws athena start-query-execution --work-group mla-academy \
  --query-string "SELECT COUNT(*) FROM mla_academy.churn WHERE signup_month='2025-06'"
```

`BytesScannedCutoffPerQuery` (1 GiB here) cancels runaway queries — a cheap
cost guard rail.

## 8. Architecture diagram

```mermaid
flowchart TB
  RAW[(S3 raw/)] --> CR[Glue crawler] --> CAT[(Glue Data Catalog)]
  RAW --> ETL[Glue ETL job<br/>bookmarks, DQ rules] --> CUR[(S3 curated/ Parquet)]
  CUR --> CR2[Crawler or partition projection] --> CAT
  CAT --> ATH[Athena workgroup<br/>scan limit, encrypted results]
  CAT --> DW[SageMaker Data Wrangler]
  ATH -->|CTAS| FEAT[(S3 features/train)]
  LF[Lake Formation<br/>column & row permissions] -. governs .- CAT
```

## 9. Practical engineering scenario

A healthcare startup's data scientists need to explore claims data in S3 with
SQL, but must not see patient names or SSNs. The data arrives daily in a new
`dt=` folder.

**Design.** Register the bucket with **Lake Formation**; grant the
`DataScientists` role `SELECT` on the `claims` table **excluding** `name` and
`ssn` columns. Use **partition projection** on `dt` so new days are queryable
immediately without crawler runs. Create an **Athena workgroup** with a
100-GB per-query scan cutoff and SSE-KMS encrypted results. Training sets are
produced by CTAS into a versioned `features/` prefix so every model can be
traced to a query.

## 10. Hands-on lab

`aws-ml-course lab D1-L03-LAB`:

1. Build a partitioned Parquet dataset locally.
2. Run `catalog_builder.py`, a local "crawler" that infers the Glue schema,
   discovers partitions and writes `glue_table.json` and `athena_ddl.sql`.
3. Run SQL-style EDA locally with pandas and compare bytes read with and
   without partition pruning (simulating Athena cost).
4. *(Optional `--aws`)* deploy the Terraform in `terraform/` (S3 bucket, Glue
   database, crawler, Athena workgroup with scan cutoff) and query with
   Athena. Cost: a few cents. Destroy with `terraform destroy`.

## 11. Common mistakes

- Expecting new partitions to appear in Athena automatically without a
  crawler run, `MSCK REPAIR TABLE`, or partition projection.
- Pointing a crawler at a prefix containing mixed schemas, producing many
  small tables or a garbage schema.
- Running `SELECT *` on wide tables in Athena during EDA.
- Granting broad `s3:*` instead of Lake Formation column-level permissions.
- Using Glue Spark for a 50-MB file (Python shell or Athena is cheaper).

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `HIVE_PARTITION_SCHEMA_MISMATCH` | Partition schema differs from table schema | Update partitions from table (crawler setting "inherit schema from table"); rewrite bad files |
| Query returns zero rows | Partitions not registered | `MSCK REPAIR TABLE` or partition projection |
| `HIVE_BAD_DATA` | Value doesn't match column type | Fix types at write time; use `TRY_CAST` |
| Crawler creates one table per folder | Folder schemas differ or not grouped | Set "Create a single schema for each S3 path"; clean source |
| Access denied despite IAM allow | Lake Formation permissions missing | Grant LF permissions to the principal |

## 13. Certification examination questions

**Q1.** New daily partitions in S3 must be queryable in Athena immediately
without running crawlers. What is the MOST operationally efficient solution?

A. Schedule a crawler every 5 minutes.
B. Configure partition projection on the table.
C. Run `MSCK REPAIR TABLE` from a Lambda function after every upload.
D. Store data unpartitioned.

<details><summary>Answer</summary>

**B.** Partition projection computes partition locations from table properties
at query time; no registration needed. A and C work but add operations/cost;
D increases scan cost.
</details>

**Q2.** Data scientists must query a table but must not see the `email`
column. Which service provides this with the LEAST effort?

A. Create a second copy of the table without the column using Glue ETL.
B. AWS Lake Formation column-level permissions.
C. An S3 bucket policy denying access to the column.
D. Amazon Macie.

<details><summary>Answer</summary>

**B.** Lake Formation grants column-level `SELECT`. A duplicates data and must
be maintained; S3 policies (C) work at object level, not column; Macie (D)
discovers sensitive data but doesn't enforce query permissions.
</details>

**Q3.** An Athena query on a 2-TB CSV table costs too much. Which TWO actions
reduce the cost of future queries? (Choose 2.)

A. Convert the data to Parquet with CTAS.
B. Partition by the column used in WHERE clauses.
C. Increase the workgroup's concurrency limit.
D. Move results to S3 Glacier.
E. Use `SELECT *` with `LIMIT 10`.

<details><summary>Answer</summary>

**A and B.** Columnar format and partition pruning reduce bytes scanned.
Concurrency (C) doesn't affect cost; Glacier for results (D) doesn't reduce
scanning; `LIMIT` (E) doesn't reduce bytes scanned for CSV.
</details>

## 14. Knowledge assessment

1. What does a crawler write into the Data Catalog?
2. When would you use Glue job bookmarks?
3. Explain why Athena CTAS is useful in an ML workflow.

<details><summary>Model answers</summary>

1. Table definitions: columns and types, SerDe/format, S3 location,
   partition keys and partition entries, classification and statistics.
2. To process only new data on scheduled incremental ETL runs, avoiding
   reprocessing and duplicates.
3. It materialises a query result (for example a filtered, joined training
   set) as compressed Parquet in a chosen S3 location, giving a reproducible,
   versionable dataset for training.
</details>

Interactive: `aws-ml-course quiz D1-L03`.

## 15. Key takeaways

- Data lake = S3 + Glue Data Catalog; everything else reads the catalog.
- Partitions must be registered (crawler/MSCK/ALTER) or projected.
- Athena cost = bytes scanned → Parquet + partitions + workgroup limits.
- Pick the lightest engine: Athena < Glue Python shell < Glue Spark < EMR.
- Lake Formation provides column/row-level governance without data copies.

## 16. Official documentation and references

- AWS Glue Data Catalog: https://docs.aws.amazon.com/glue/latest/dg/catalog-and-crawler.html
- Glue crawlers: https://docs.aws.amazon.com/glue/latest/dg/add-crawler.html
- Glue job bookmarks: https://docs.aws.amazon.com/glue/latest/dg/monitor-continuations.html
- Athena partition projection: https://docs.aws.amazon.com/athena/latest/ug/partition-projection.html
- Athena CTAS: https://docs.aws.amazon.com/athena/latest/ug/ctas.html
- Athena workgroups: https://docs.aws.amazon.com/athena/latest/ug/workgroups-manage-queries-control-costs.html
- Lake Formation permissions: https://docs.aws.amazon.com/lake-formation/latest/dg/lake-formation-permissions.html
