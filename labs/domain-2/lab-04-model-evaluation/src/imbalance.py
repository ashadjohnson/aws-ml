"""Step 3 - accuracy is misleading at 2% fraud; compare class weighting."""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, average_precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aws_ml_course.datasets import make_transactions
from aws_ml_course.labkit import heading, logistic_regression, out, table, write_json

df = make_transactions(n=30000, seed=7).sort_values("event_time")
X = df[["amount", "hour", "distance_from_home_km", "txn_count_24h"]]
cut = int(len(df) * 0.75)
Xtr, Xva, ytr, yva = X.iloc[:cut], X.iloc[cut:], df.is_fraud.iloc[:cut], df.is_fraud.iloc[cut:]
models = {
    "always 'not fraud'": DummyClassifier(strategy="most_frequent"),
    "logistic regression": make_pipeline(StandardScaler(), logistic_regression()),
    "logistic regression, class_weight=balanced": make_pipeline(StandardScaler(), logistic_regression(class_weight="balanced")),
    "gradient boosting": HistGradientBoostingClassifier(max_iter=200, random_state=0),
    "gradient boosting, class_weight=balanced": HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=0),
}
rows = []
for name, m in models.items():
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xva)[:, 1]
    rows.append({"model": name, "accuracy": round(accuracy_score(yva, p >= 0.5), 4),
                 "recall@0.5": round(recall_score(yva, p >= 0.5, zero_division=0), 4),
                 "roc_auc": round(roc_auc_score(yva, p), 4), "pr_auc": round(average_precision_score(yva, p), 4)})
heading(f"Imbalanced data: fraud rate {yva.mean():.2%}")
table(rows)
print("\nAccuracy rewards predicting the majority class. PR AUC focuses on the rare positive class;"
      "\nclass weights mostly move the operating point (recall at 0.5) rather than ranking quality (AUC).")
write_json(out("imbalance.json"), rows)
