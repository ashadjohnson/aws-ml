"""Step 1 - write churn data as Parquet partitioned by region and signup_month."""
import pyarrow as pa
import pyarrow.parquet as pq

from aws_ml_course.datasets import make_churn
from aws_ml_course.labkit import heading, out

df = make_churn(n=8000, seed=7)
df = df.dropna(subset=["region"]).drop_duplicates("customer_id")
df["signup_month"] = df["signup_date"].dt.strftime("%Y-%m")
root = out("lake", "churn")
pq.write_to_dataset(pa.Table.from_pandas(df, preserve_index=False), str(root),
                    partition_cols=["region", "signup_month"], existing_data_behavior="delete_matching")
files = list(root.rglob("*.parquet"))
heading("Data lake")
print(f"{len(df)} rows -> {len(files)} files under {root}/region=*/signup_month=*/")
