"""Create output/raw.csv with realistic problems and a ground-truth file of injected outliers."""
import numpy as np

from aws_ml_course.datasets import make_churn
from aws_ml_course.labkit import heading, out, write_json

rng = np.random.default_rng(2024)
df = make_churn(n=6000, seed=11, dirty=False)
n = len(df)
for col in ["usage_hours", "monthly_fee", "age"]:
    df.loc[rng.random(n) < 0.04, col] = np.nan
df.loc[rng.random(n) < 0.02, "region"] = None
messy = rng.random(n) < 0.05                                       # inconsistent formatting
df.loc[messy, "region"] = df.loc[messy, "region"].str.upper().radd("  ")
df.loc[rng.choice(n, 12, replace=False), "monthly_fee"] = -df["monthly_fee"].abs().iloc[:12].values   # sign errors
df.loc[rng.choice(n, 8, replace=False), "age"] = rng.choice([0, 150, 999], 8)                         # impossible
outlier_idx = rng.choice(n, 30, replace=False)
df.loc[outlier_idx, "usage_hours"] = df["usage_hours"].quantile(0.99) * rng.uniform(1.6, 6, 30)
truth = df.loc[outlier_idx, "customer_id"].tolist()
dups = df.sample(60, random_state=1)
df = (__import__("pandas").concat([df, dups], ignore_index=True).sample(frac=1, random_state=3).reset_index(drop=True))
df.to_csv(out("raw.csv"), index=False)
write_json(out("truth_outliers.json"), truth)
heading("Raw dataset")
print(f"rows={len(df)} (incl. 60 exact duplicates), injected usage outliers={len(truth)}")
