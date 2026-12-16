"""Validate D1-L01-LAB outputs."""
from pathlib import Path

import pandas as pd

from aws_ml_course.labkit import Checks, read_json

c = Checks("D1-L01-LAB")
c.file("output/churn.csv", "raw CSV generated (step 1)")
parts = list(Path("output/parquet/churn").glob("signup_month=*"))
c.require(len(parts) >= 6, f"Parquet partitioned by signup_month ({len(parts)} partitions)", "run step 2")
if Path("output/conversion_report.json").exists():
    r = read_json("output/conversion_report.json")
    c.require(r["single_parquet_bytes"] < 0.6 * r["csv_bytes"], f"Parquet at least 40% smaller than CSV ({r['reduction_pct']}%)")
    df = pd.read_parquet("output/parquet/churn")
    c.require(len(df) == len(pd.read_csv("output/churn.csv")), "Parquet row count matches CSV")
else:
    c.require(False, "conversion report exists", "run step 2")
if Path("output/read_benchmark.json").exists():
    rows = read_json("output/read_benchmark.json")
    c.require(rows[3]["bytes_read"] < rows[0]["bytes_read"] / 4, "projection + pruning reads < 25% of full-scan bytes")
else:
    c.require(False, "read benchmark exists", "run step 3")
small, large = Path("output/stream_summary_small.json"), Path("output/stream_summary_large.json")
if small.exists() and large.exists():
    s, l = read_json(small), read_json(large)
    c.require(s["files"] > l["files"], f"smaller Firehose buffer produced more files ({s['files']} vs {l['files']})")
    c.require(any(Path("output/stream/small").rglob("hour=*")), "stream output uses year=/month=/day=/hour= prefixes")
else:
    c.require(False, "both streaming simulations ran", "run step 4")
c.finish()
