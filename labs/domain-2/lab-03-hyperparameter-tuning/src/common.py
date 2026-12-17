import pandas as pd

from aws_ml_course.datasets import make_churn


def churn_xy(n=4000, seed=31):
    df = make_churn(n=n, seed=seed, dirty=False)
    X = pd.get_dummies(df[["tenure_months", "monthly_fee", "usage_hours", "support_calls", "age", "plan", "region",
                           "channel"]], columns=["plan", "region", "channel"], dtype=float)
    return X, df["churned"].to_numpy()
