"""Step 1 - train a gradient boosting fraud model and save validation scores."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from aws_ml_course.datasets import make_transactions
from aws_ml_course.labkit import heading, out

FEATURES = ["amount", "hour", "distance_from_home_km", "txn_count_24h", "merchant_category"]
df = make_transactions(n=30000, seed=7)
df["merchant_category"] = df["merchant_category"].astype("category")
df = df.sort_values("event_time")
cut = int(len(df) * 0.75)
train, valid = df.iloc[:cut], df.iloc[cut:]
model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, categorical_features="from_dtype", random_state=0)
model.fit(train[FEATURES], train.is_fraud)
scores = pd.DataFrame({"y_true": valid.is_fraud.to_numpy(), "score": model.predict_proba(valid[FEATURES])[:, 1],
                       "amount": valid.amount.to_numpy()})
scores.to_csv(out("fraud_scores.csv"), index=False)
heading("Fraud model")
print(f"train {len(train)} rows, validation {len(valid)} rows, fraud rate {valid.is_fraud.mean():.3%} (time-based split)")
