"""Create a baseline dataset and two production windows: one stable, one drifted with a unit bug."""
import numpy as np

from aws_ml_course.datasets import make_churn
from aws_ml_course.labkit import out

FEATURES = ["tenure_months", "plan", "monthly_fee", "usage_hours", "support_calls", "region", "channel", "age"]


def main():
    out("data").mkdir(parents=True, exist_ok=True)
    baseline = make_churn(5000, seed=1, dirty=False)[FEATURES]
    stable = make_churn(2000, seed=2, dirty=False)[FEATURES]
    drift = make_churn(2000, seed=3, drift=True, dirty=False)[FEATURES]
    rng = np.random.default_rng(7)
    # Unit bug: an upstream service started sending monthly_fee in cents for 30% of rows
    cents = rng.random(len(drift)) < 0.30
    drift.loc[cents, "monthly_fee"] = (drift.loc[cents, "monthly_fee"] * 100).round(0)
    # A new plan nobody trained on, and a broken age field for a few rows
    drift.loc[rng.random(len(drift)) < 0.05, "plan"] = "enterprise"
    drift.loc[rng.random(len(drift)) < 0.04, "age"] = np.nan
    for name, df in [("baseline", baseline), ("window_stable", stable), ("window_drift", drift)]:
        df.to_csv(out("data", f"{name}.csv"), index=False)
        print(f"{name:<14} {len(df):>5} rows  usage_hours mean {df.usage_hours.mean():6.2f}  "
              f"monthly_fee max {df.monthly_fee.max():8.2f}  plans {sorted(df.plan.dropna().unique())}")


if __name__ == "__main__":
    main()
