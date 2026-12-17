"""Compare outlier detectors on usage_hours against the injected ground truth."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from aws_ml_course.labkit import heading, read_json, table, write_json
from cleaning import standardize

df = standardize(pd.read_csv("output/raw.csv", parse_dates=["signup_date"]))
df = df.dropna(subset=["usage_hours"]).reset_index(drop=True)
truth = set(read_json("output/truth_outliers.json"))
y = df["customer_id"].isin(truth).to_numpy()
u = df["usage_hours"]

z = (u - u.mean()) / u.std()
lo, hi = (lambda q1, q3: (q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)))(*np.log1p(u).quantile([0.25, 0.75]))
iso = IsolationForest(contamination=0.01, random_state=0).fit(
    np.column_stack([np.log1p(u), df["support_calls"], df["tenure_months"]]))
detectors = {
    "z-score |z|>3 (raw)": (z.abs() > 3).to_numpy(),
    "IQR 1.5 (raw)": ((u < u.quantile(.25) - 1.5 * (u.quantile(.75) - u.quantile(.25))) |
                      (u > u.quantile(.75) + 1.5 * (u.quantile(.75) - u.quantile(.25)))).to_numpy(),
    "IQR 1.5 on log1p": ((np.log1p(u) < lo) | (np.log1p(u) > hi)).to_numpy(),
    "Isolation Forest (1%)": iso.predict(np.column_stack([np.log1p(u), df["support_calls"], df["tenure_months"]])) == -1,
}
rows = []
for name, flagged in detectors.items():
    tp = int((flagged & y).sum())
    rows.append({"detector": name, "flagged": int(flagged.sum()), "true_positives": tp,
                 "precision": round(tp / max(1, flagged.sum()), 3), "recall": round(tp / y.sum(), 3)})
heading(f"Outlier detection ({int(y.sum())} injected outliers among {len(df)} rows)")
table(rows, floatfmt=".3f")
print("\nRead the table: raw z-score assumes a symmetric, light-tailed distribution and its mean/std are"
      "\ninflated by the outliers (masking), so moderate outliers slip through; raw IQR flags many valid"
      "\nheavy-tail values; IQR in log space fits skewed usage data. Isolation Forest is multivariate and"
      "\nneeds a contamination guess - tune it, and always review flagged rows before removing them.")
write_json("output/outliers.json", rows)
