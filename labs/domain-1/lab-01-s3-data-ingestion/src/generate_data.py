"""Step 1 - generate the synthetic churn dataset as CSV (the 'raw landing zone')."""
import argparse

from aws_ml_course.datasets import make_churn
from aws_ml_course.labkit import heading, out

parser = argparse.ArgumentParser()
parser.add_argument("--rows", type=int, default=5000)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

df = make_churn(n=args.rows, seed=args.seed)
path = out("churn.csv")
df.to_csv(path, index=False)
heading("Raw dataset")
print(f"wrote {path} rows={len(df)} columns={len(df.columns)} size={path.stat().st_size/1e6:.3f} MB")
print("missing values per column:", {k: int(v) for k, v in df.isna().sum().items() if v})
print(f"duplicate customer_id rows: {int(df.customer_id.duplicated().sum())}")
print(f"churn rate: {df.churned.mean():.3f}")
