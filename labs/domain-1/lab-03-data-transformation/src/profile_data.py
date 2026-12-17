"""Profile output/raw.csv: types, missing %, distinct values, numeric summary."""
import pandas as pd

from aws_ml_course.labkit import heading, out, table, write_json

df = pd.read_csv("output/raw.csv", parse_dates=["signup_date"])
rows = []
for col in df.columns:
    s = df[col]
    row = {"column": col, "dtype": str(s.dtype), "missing_pct": round(100 * s.isna().mean(), 2),
           "distinct": int(s.nunique())}
    if pd.api.types.is_numeric_dtype(s):
        row |= {"min": float(s.min()), "p50": float(s.median()), "max": float(s.max())}
    rows.append(row)
heading("Column profile")
table(rows, ["column", "dtype", "missing_pct", "distinct", "min", "p50", "max"], floatfmt=".2f")
profile = {"rows": len(df), "exact_duplicates": int(df.duplicated().sum()),
           "duplicate_ids": int(df.customer_id.duplicated().sum()),
           "region_values": sorted(map(str, df.region.dropna().unique())), "columns": rows}
print(f"\nexact duplicate rows: {profile['exact_duplicates']}, duplicate customer_id: {profile['duplicate_ids']}")
print("region values:", profile["region_values"])
write_json(out("profile.json"), profile)
