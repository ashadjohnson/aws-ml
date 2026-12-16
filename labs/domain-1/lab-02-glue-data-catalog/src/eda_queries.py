"""Step 3 - SQL-style EDA with pandas plus an Athena bytes-scanned / cost simulation."""
from pathlib import Path

import pyarrow.dataset as ds
import pyarrow.parquet as pq

from aws_ml_course.labkit import heading, out, table, write_json

PRICE_PER_TB = 5.0              # USD per TB scanned (check current Athena pricing)
MIN_BYTES = 10 * 1024 * 1024    # Athena bills at least 10 MB per query
root = Path("output/lake/churn")
dataset = ds.dataset(str(root), format="parquet", partitioning="hive")


def scanned(columns, filt):
    total = 0
    for frag in dataset.get_fragments(filter=filt):
        meta = pq.ParquetFile(frag.path).metadata
        for rg in range(meta.num_row_groups):
            for c in range(meta.num_columns):
                col = meta.row_group(rg).column(c)
                if columns is None or col.path_in_schema in columns:
                    total += col.total_compressed_size
    return total


queries = [
    ("SELECT * (no WHERE)", None, None),
    ("churn rate by plan", ["plan", "churned"], None),
    ("churn rate by plan WHERE region='us-east'", ["plan", "churned"], ds.field("region") == "us-east"),
    ("avg usage WHERE region='us-east' AND month='2025-06'", ["usage_hours"],
     (ds.field("region") == "us-east") & (ds.field("signup_month") == "2025-06")),
]
rows = []
for sql, cols, filt in queries:
    b = scanned(cols, filt)
    rows.append({"query": sql, "bytes_scanned": b, "billed_bytes": max(b, MIN_BYTES),
                 "cost_per_1M_queries_usd": round(max(b, MIN_BYTES) / 1e12 * PRICE_PER_TB * 1e6, 2)})
heading("Bytes scanned per query (Athena-style)")
table(rows)
print("\nAt lab scale everything is under Athena's 10 MB minimum; the relative bytes are what matter.")

df = dataset.to_table(columns=["plan", "region", "churned", "usage_hours", "support_calls"]).to_pandas()
heading("EDA: churn rate by plan and region (SELECT plan, region, avg(churned) ... GROUP BY)")
pivot = df.pivot_table(index="plan", columns="region", values="churned", aggfunc="mean").round(3)
print(pivot.to_string())
heading("EDA: support calls vs churn")
print(df.groupby("support_calls")["churned"].agg(["mean", "count"]).head(8).round(3).to_string())
write_json(out("athena_scan_report.json"), rows)
