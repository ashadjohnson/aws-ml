"""Train the small numeric churn model used by the simulations (and packaged for the serverless step)."""
from pathlib import Path

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier

from aws_ml_course.datasets import make_churn

FEATURES = ["tenure_months", "monthly_fee", "usage_hours", "support_calls"]


def get_model(path="output/model/model.joblib"):
    p = Path(path)
    if p.exists():
        return joblib.load(p)
    df = make_churn(n=5000, seed=17, dirty=False)
    model = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(df[FEATURES], df.churned)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, p)
    return model
