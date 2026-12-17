"""Glue-style ETL job: validated JSON Lines -> deduplicated, typed, partitioned Parquet (curated zone),
plus a Data Catalog table definition and Athena DDL with partition projection.

In AWS this is a Glue job (Spark) with a job bookmark so each run processes only new files; locally the
bookmark is output/etl_bookmark.json and the engine is pandas.
"""
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from aws_ml_course.labkit import out, write_json

ROOT = Path("output/s3/local-bucket")
BOOKMARK = Path("output/etl_bookmark.json")
SCHEMA = pa.schema([("transaction_id", pa.int64()), ("event_time", pa.timestamp("ms")), ("amount", pa.float64()),
                    ("hour", pa.int8()), ("merchant_category", pa.string()), ("distance_from_home_km", pa.float64()),
                    ("txn_count_24h", pa.int16()), ("is_fraud", pa.int8())])


def main():
    done = set(json.loads(BOOKMARK.read_text())["processed"]) if BOOKMARK.exists() else set()
    files = sorted(p for p in (ROOT / "validated").rglob("*.jsonl") if p.as_posix() not in done)
    if not files:
        print("bookmark: no new files to process")
        return
    df = pd.concat([pd.read_json(p, lines=True) for p in files], ignore_index=True)
    before = len(df)
    df = df.drop_duplicates("transaction_id")
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True).dt.tz_localize(None)
    df["month"] = df["event_time"].dt.strftime("%Y-%m")
    curated = ROOT / "curated" / "transactions"
    for month, part in df.groupby("month"):
        table = pa.Table.from_pandas(part.drop(columns=["month"]).sort_values("event_time"), schema=SCHEMA, preserve_index=False)
        target = curated / f"month={month}"
        target.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, target / f"part-{len(list(target.glob('*.parquet'))):05d}.snappy.parquet", compression="snappy")
    BOOKMARK.write_text(json.dumps({"processed": sorted(done | {p.as_posix() for p in files})}, indent=1))
    glue_type = {"int64": "bigint", "timestamp[ms]": "timestamp", "double": "double", "int8": "tinyint",
                 "string": "string", "int16": "smallint"}
    columns = [{"Name": f.name, "Type": glue_type[str(f.type)]} for f in SCHEMA]
    months = sorted(df["month"].unique())
    write_json(out("glue_table.json"), {"DatabaseName": "mla_p1", "TableInput": {
        "Name": "transactions", "TableType": "EXTERNAL_TABLE",
        "StorageDescriptor": {"Columns": columns, "Location": "s3://<bucket>/curated/transactions/",
                              "InputFormat": "org.apache.hadoop.hive.ql.io.parquet.MapredParquetInputFormat",
                              "OutputFormat": "org.apache.hadoop.hive.ql.io.parquet.MapredParquetOutputFormat",
                              "SerdeInfo": {"SerializationLibrary": "org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe"}},
        "PartitionKeys": [{"Name": "month", "Type": "string"}],
        "Parameters": {"classification": "parquet", "projection.enabled": "true", "projection.month.type": "date",
                       "projection.month.format": "yyyy-MM", "projection.month.range": f"{months[0]},NOW",
                       "projection.month.interval": "1", "projection.month.interval.unit": "MONTHS",
                       "storage.location.template": "s3://<bucket>/curated/transactions/month=${month}/"}}})
    cols = ",\n  ".join(f"{c['Name']} {c['Type']}" for c in columns)
    out("athena_ddl.sql").write_text(
        f"CREATE EXTERNAL TABLE mla_p1.transactions (\n  {cols}\n)\nPARTITIONED BY (month string)\nSTORED AS PARQUET\n"
        "LOCATION 's3://<bucket>/curated/transactions/'\nTBLPROPERTIES ('projection.enabled'='true', 'projection.month.type'='date',\n"
        f"  'projection.month.format'='yyyy-MM', 'projection.month.range'='{months[0]},NOW', 'projection.month.interval'='1',\n"
        "  'projection.month.interval.unit'='MONTHS');\n")
    raw_bytes = sum(p.stat().st_size for p in files)
    cur_bytes = sum(p.stat().st_size for p in curated.rglob("*.parquet"))
    report = {"files_processed": len(files), "rows_in": before, "duplicates_removed": before - len(df), "rows_out": len(df),
              "partitions": months, "raw_bytes": raw_bytes, "curated_bytes": cur_bytes}
    write_json(out("etl_report.json"), report)
    print(json.dumps(report, indent=2))
    print(f"curated Parquet is {100 * (1 - cur_bytes / raw_bytes):.0f}% smaller than the raw JSON")


if __name__ == "__main__":
    main()
