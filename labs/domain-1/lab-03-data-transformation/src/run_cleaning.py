"""Fit cleaning stats on the training period (time-based split) and apply them to train and test."""
import pandas as pd

from aws_ml_course.labkit import heading, out, write_json
from cleaning import apply, fit

raw = pd.read_csv("output/raw.csv", parse_dates=["signup_date"])
cutoff = raw["signup_date"].quantile(0.8)
train_raw, test_raw = raw[raw.signup_date <= cutoff], raw[raw.signup_date > cutoff]
stats = fit(train_raw)
train, test = apply(train_raw, stats), apply(test_raw, stats)
train.to_csv(out("clean_train.csv"), index=False)
test.to_csv(out("clean_test.csv"), index=False)
write_json(out("cleaning_stats.json"), stats | {"split_cutoff": str(cutoff)})
heading("Cleaning")
print(f"time split at {cutoff.date()}: train {len(train_raw)}->{len(train)} rows, test {len(test_raw)}->{len(test)} rows")
print("fitted statistics (training period only):")
for k, v in stats.items():
    print(f"  {k}: {v}")
