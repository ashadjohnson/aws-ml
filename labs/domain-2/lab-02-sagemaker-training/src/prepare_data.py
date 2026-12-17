"""Step 1 - write CSV channels: output/data/train/train.csv and output/data/validation/validation.csv."""
import pandas as pd

from aws_ml_course.datasets import make_churn
from aws_ml_course.labkit import heading, out

df = make_churn(n=6000, seed=8, dirty=False)
X = pd.get_dummies(df[["tenure_months", "monthly_fee", "usage_hours", "support_calls", "age", "plan", "channel"]],
                   columns=["plan", "channel"], dtype=float)
data = pd.concat([df["churned"], X], axis=1)          # label first: also what built-in XGBoost expects
cutoff = int(len(data) * 0.8)
data.iloc[:cutoff].to_csv(out("data", "train", "train.csv"), index=False)
data.iloc[cutoff:].to_csv(out("data", "validation", "validation.csv"), index=False)
heading("Channels")
print(f"train: {cutoff} rows, validation: {len(data) - cutoff} rows, {X.shape[1]} features, label column first")
print("SageMaker would mount these at /opt/ml/input/data/train and /opt/ml/input/data/validation")
