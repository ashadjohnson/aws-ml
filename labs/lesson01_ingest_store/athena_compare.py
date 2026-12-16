"""Step 4: register one Athena table per format and compare bytes scanned.

    python athena_compare.py --bucket <lab-bucket> --workgroup mla-lab --database mla_lab

Runs the same three queries against the CSV, JSON and Parquet tables and prints
DataScannedInBytes (what Athena bills on) and engine time for each.
Cost at $5 per TB scanned with a 10 MB minimum per query: well under $0.01 for the whole run.
"""
from __future__ import annotations

import argparse
import time

import boto3

from _paths import S3_PREFIX, human

COLUMNS = """
  event_id bigint,
  customer_id bigint,
  {ts_col},
  event_type string,
  plan string,
  region string,
  device string,
  session_minutes double,
  amount_usd double"""


def ddl_statements(database: str, bucket: str, prefix: str = S3_PREFIX,
                   first_day: str = "2026-01-01", last_day: str = "2026-03-31") -> dict[str, list[str]]:
    """DDL per table. Athena DDL statements are free; only DML is billed by bytes scanned."""
    loc = f"s3://{bucket}/{prefix}"
    csv = f"""
CREATE EXTERNAL TABLE IF NOT EXISTS {database}.events_csv ({COLUMNS.format(ts_col='event_ts string')},
  event_date string)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
LOCATION '{loc}/csv/'
TBLPROPERTIES ('skip.header.line.count'='1')"""

    json = f"""
CREATE EXTERNAL TABLE IF NOT EXISTS {database}.events_json ({COLUMNS.format(ts_col='event_ts string')},
  event_date string)
ROW FORMAT SERDE 'org.openx.data.jsonserde.JsonSerDe'
LOCATION '{loc}/json/'"""

    # Partition projection: Athena computes partition locations from these properties,
    # so no Glue crawler or MSCK REPAIR TABLE is needed when new days arrive.
    parquet = f"""
CREATE EXTERNAL TABLE IF NOT EXISTS {database}.events_parquet ({COLUMNS.format(ts_col='event_ts timestamp')})
PARTITIONED BY (event_date string)
STORED AS PARQUET
LOCATION '{loc}/parquet/'
TBLPROPERTIES (
  'projection.enabled'='true',
  'projection.event_date.type'='date',
  'projection.event_date.format'='yyyy-MM-dd',
  'projection.event_date.range'='{first_day},{last_day}',
  'storage.location.template'='{loc}/parquet/event_date=${{event_date}}/'
)"""
    return {"csv": [csv], "json": [json], "parquet": [parquet]}


QUERIES = {
    "Q1 count all rows": "SELECT count(*) FROM {t}",
    "Q2 two columns, full scan": "SELECT event_type, avg(session_minutes) FROM {t} GROUP BY 1",
    "Q3 one week of payments": (
        "SELECT region, sum(amount_usd) FROM {t} "
        "WHERE event_date BETWEEN '2026-02-01' AND '2026-02-07' AND event_type = 'payment' GROUP BY 1"
    ),
}


def run(athena, sql: str, workgroup: str, database: str) -> dict:
    qid = athena.start_query_execution(
        QueryString=sql, WorkGroup=workgroup, QueryExecutionContext={"Database": database}
    )["QueryExecutionId"]
    while True:
        q = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]
        state = q["Status"]["State"]
        if state in ("SUCCEEDED", "FAILED", "CANCELLED"):
            break
        time.sleep(1)
    if state != "SUCCEEDED":
        raise RuntimeError(f"{state}: {q['Status'].get('StateChangeReason')}\n{sql}")
    return q["Statistics"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--workgroup", default="mla-lab")
    ap.add_argument("--database", default="mla_lab")
    args = ap.parse_args()
    athena = boto3.client("athena")

    for stmts in ddl_statements(args.database, args.bucket).values():
        for sql in stmts:
            run(athena, sql, args.workgroup, args.database)

    print(f"{'query':28} {'format':8} {'scanned':>12} {'engine ms':>10}")
    for label, template in QUERIES.items():
        for fmt in ("csv", "json", "parquet"):
            stats = run(athena, template.format(t=f"events_{fmt}"), args.workgroup, args.database)
            print(f"{label:28} {fmt:8} {human(stats['DataScannedInBytes']):>12} "
                  f"{stats['EngineExecutionTimeInMillis']:>10,}")


if __name__ == "__main__":
    main()
