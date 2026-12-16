"""Step 2 - CSV -> Snappy Parquet partitioned by signup_month (Hive style)."""
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from aws_ml_course.labkit import heading, out, write_json

csv = out("churn.csv")
df = pd.read_csv(csv, parse_dates=["signup_date"])
df["signup_month"] = df["signup_date"].dt.strftime("%Y-%m")

target = out("parquet", "churn")
table = pa.Table.from_pandas(df, preserve_index=False)
pq.write_to_dataset(table, root_path=str(target), partition_cols=["signup_month"],
                    compression="snappy", existing_data_behavior="delete_matching")

files = list(target.rglob("*.parquet"))
parquet_bytes = sum(f.stat().st_size for f in files)
csv_bytes = csv.stat().st_size
partitions = sorted({f.parent.name for f in files})
single = out("churn_single.parquet")
df.drop(columns=["signup_month"]).to_parquet(single, compression="snappy", index=False)

report = {
    "csv_bytes": csv_bytes,
    "parquet_bytes": parquet_bytes,
    "single_parquet_bytes": single.stat().st_size,
    "reduction_pct": round(100 * (1 - single.stat().st_size / csv_bytes), 1),
    "partitioned_reduction_pct": round(100 * (1 - parquet_bytes / csv_bytes), 1),
    "partitions": partitions,
    "files": len(files),
    "schema": {f.name: str(f.type) for f in table.schema},
}
write_json(out("conversion_report.json"), report)
heading("Conversion")
print(f"CSV {csv_bytes/1e6:.3f} MB -> single Parquet file {report['single_parquet_bytes']/1e6:.3f} MB "
      f"({report['reduction_pct']}% smaller)")
print(f"partitioned Parquet: {parquet_bytes/1e6:.3f} MB in {len(files)} files "
      f"({report['partitioned_reduction_pct']}% smaller). Each tiny file repeats schema/footer overhead: "
      "this is the small-files problem - aim for 128 MB-1 GB files at real scale.")
print("partitions:", ", ".join(partitions))
