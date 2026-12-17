"""Step 1 - infer problem type from the target and compute naive baselines."""
import numpy as np
import pandas as pd

from aws_ml_course.datasets import make_churn, make_house_prices, make_sensor_series
from aws_ml_course.labkit import heading, out, table, write_json


def infer(target: pd.Series | None) -> str:
    if target is None:
        return "unsupervised (clustering / anomaly detection)"
    if not pd.api.types.is_numeric_dtype(target) or target.nunique() <= 2:
        return "binary classification" if target.nunique() == 2 else "multiclass classification"
    if target.nunique() <= 20 and (target == target.round()).all():
        return "multiclass classification (or ordinal regression)"
    return "regression"


churn, houses, sensors = make_churn(dirty=False), make_house_prices(), make_sensor_series()
rows = []
y = churn["churned"]
rows.append({"dataset": "churn", "target": "churned", "problem": infer(y),
             "baseline": f"predict majority class: accuracy={max(y.mean(), 1 - y.mean()):.3f}, ROC AUC=0.5"})
p = houses["price"]
rows.append({"dataset": "house prices", "target": "price", "problem": infer(p),
             "baseline": f"predict mean: RMSE={np.sqrt(((p - p.mean())**2).mean()):,.0f} (= std of price)"})
rows.append({"dataset": "sensors", "target": "(none at training time)", "problem": infer(None),
             "baseline": f"anomaly share in labelled hold-out = {sensors.is_anomaly.mean():.3%} -> use Random Cut Forest / Isolation Forest"})
heading("Problem framing")
table(rows)
write_json(out("problem_types.json"), rows)
