"""Validate D1-L03-LAB outputs."""
from pathlib import Path

from aws_ml_course.labkit import Checks, read_json

c = Checks("D1-L03-LAB")
c.require(any(Path("output/lake/churn").glob("region=*/signup_month=*")), "lake uses region=/signup_month= layout", "run step 1")
if c.file("output/glue_table.json", "crawler wrote output/glue_table.json", "run step 2"):
    spec = read_json("output/glue_table.json")
    t = spec["TableInput"]
    cols = {x["Name"]: x["Type"] for x in t["StorageDescriptor"]["Columns"]}
    c.require([k["Name"] for k in t["PartitionKeys"]] == ["region", "signup_month"], "partition keys are region, signup_month")
    c.require("region" not in cols and "signup_month" not in cols, "partition keys are not duplicated as columns")
    c.require(cols.get("churned") == "bigint" and cols.get("monthly_fee") == "double", "numeric Glue types inferred")
    c.require(cols.get("signup_date") == "timestamp", "timestamp type inferred for signup_date")
    c.require(len(spec["Partitions"]) >= 20, f"{len(spec['Partitions'])} partitions discovered")
if c.file("output/athena_ddl.sql", "Athena DDL written"):
    sql = Path("output/athena_ddl.sql").read_text()
    c.require("PARTITIONED BY" in sql and "STORED AS PARQUET" in sql, "DDL declares partitions and Parquet")
if c.file("output/athena_scan_report.json", "scan report written", "run step 3"):
    rows = read_json("output/athena_scan_report.json")
    c.require(rows[-1]["bytes_scanned"] < rows[0]["bytes_scanned"] / 20, "pruned + projected query scans < 5% of SELECT *")
c.finish()
