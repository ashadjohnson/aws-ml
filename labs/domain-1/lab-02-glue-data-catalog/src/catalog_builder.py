"""Step 2 - a local 'Glue crawler'.

Walks a Hive-partitioned Parquet prefix, infers the table schema from the
Parquet footers, discovers partition keys/values from folder names, and
writes a Glue CreateTable-style JSON plus Athena DDL. This is what an AWS
Glue crawler does for you (plus classifiers, schema-change policies and
incremental crawls).
"""
import argparse
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

from aws_ml_course.labkit import heading, out, write_json

ARROW_TO_GLUE = {
    "string": "string", "large_string": "string", "int64": "bigint", "int32": "int", "int16": "smallint",
    "int8": "tinyint", "double": "double", "float": "float", "bool": "boolean", "date32[day]": "date",
}


def glue_type(arrow_type: str) -> str:
    if arrow_type.startswith("timestamp"):
        return "timestamp"
    if arrow_type.startswith("decimal"):
        return arrow_type.replace("decimal128", "decimal")
    return ARROW_TO_GLUE.get(arrow_type, "string")


def infer_partition_type(values: list[str]) -> str:
    if all(re.fullmatch(r"-?\d+", v) for v in values):
        return "bigint"
    return "string"


def crawl(root: Path, table: str, database: str, location: str | None = None) -> dict:
    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise SystemExit(f"No Parquet files under {root}")
    keys: list[str] = []
    partitions: dict[tuple, int] = {}
    columns: dict[str, str] = {}
    for f in files:
        rel = f.relative_to(root).parts[:-1]
        kv = [p.split("=", 1) for p in rel if "=" in p]
        if not keys:
            keys = [k for k, _ in kv]
        elif [k for k, _ in kv] != keys:
            raise SystemExit(f"Inconsistent partition layout at {f}")   # a crawler would create separate tables
        partitions[tuple(v for _, v in kv)] = partitions.get(tuple(v for _, v in kv), 0) + 1
        for field in pq.read_schema(f):
            if field.name in keys or field.name.startswith("__"):
                continue
            t = glue_type(str(field.type))
            if field.name in columns and columns[field.name] != t:
                columns[field.name] = "string"                         # schema conflict -> widen
            columns.setdefault(field.name, t)
    values_by_key = {k: sorted({p[i] for p in partitions}) for i, k in enumerate(keys)}
    location = location or f"s3://<bucket>/{root.as_posix()}/"
    return {
        "DatabaseName": database,
        "TableInput": {
            "Name": table,
            "TableType": "EXTERNAL_TABLE",
            "Parameters": {"classification": "parquet", "partition_count": str(len(partitions))},
            "StorageDescriptor": {
                "Columns": [{"Name": n, "Type": t} for n, t in columns.items()],
                "Location": location,
                "InputFormat": "org.apache.hadoop.hive.ql.io.parquet.MapredParquetInputFormat",
                "OutputFormat": "org.apache.hadoop.hive.ql.io.parquet.MapredParquetOutputFormat",
                "SerdeInfo": {"SerializationLibrary": "org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe"},
            },
            "PartitionKeys": [{"Name": k, "Type": infer_partition_type(values_by_key[k])} for k in keys],
        },
        "Partitions": [dict(zip(keys, p)) | {"files": n} for p, n in sorted(partitions.items())],
    }


def ddl(spec: dict) -> str:
    t = spec["TableInput"]
    cols = ",\n".join(f"  `{c['Name']}` {c['Type']}" for c in t["StorageDescriptor"]["Columns"])
    parts = ", ".join(f"`{k['Name']}` {k['Type']}" for k in t["PartitionKeys"])
    return (f"CREATE EXTERNAL TABLE IF NOT EXISTS `{spec['DatabaseName']}`.`{t['Name']}` (\n{cols}\n)\n"
            f"PARTITIONED BY ({parts})\nSTORED AS PARQUET\nLOCATION '{t['StorageDescriptor']['Location']}'\n"
            "TBLPROPERTIES ('parquet.compression'='SNAPPY');\n\n"
            f"-- Load partitions that follow the key=value layout:\nMSCK REPAIR TABLE `{spec['DatabaseName']}`.`{t['Name']}`;\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--table", default="churn")
    ap.add_argument("--database", default="mla_lake")
    ap.add_argument("--location")
    a = ap.parse_args()
    spec = crawl(Path(a.root), a.table, a.database, a.location)
    write_json(out("glue_table.json"), spec)
    out("athena_ddl.sql").write_text(ddl(spec))
    t = spec["TableInput"]
    heading("Crawler result")
    print(f"table {a.database}.{a.table}: {len(t['StorageDescriptor']['Columns'])} columns, "
          f"partition keys {[k['Name'] for k in t['PartitionKeys']]}, {len(spec['Partitions'])} partitions")
    for c in t["StorageDescriptor"]["Columns"]:
        print(f"  {c['Name']:<15} {c['Type']}")
    print("\nwrote output/glue_table.json and output/athena_ddl.sql")
