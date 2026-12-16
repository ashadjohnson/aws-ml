import pandas as pd

from aws_ml_course.datasets import make_churn

FEATURES = ["tenure_months", "monthly_fee", "usage_hours", "support_calls", "age", "plan", "region", "channel"]


def churn_xy(n=5000):
    df = make_churn(n=n, seed=21, dirty=False)
    X = pd.get_dummies(df[FEATURES], columns=["plan", "region", "channel"], dtype=float)
    return X, df["churned"].to_numpy()
