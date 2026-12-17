"""Step 1 - baseline vs engineered features with logistic regression."""
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from aws_ml_course.labkit import heading, out, table, write_json
from features import CATEGORICAL, ENGINEERED, RAW_NUMERIC, add_features, build_preprocessor, load, time_split

df = add_features(load())
train, test = time_split(df)
rows = []
for name, num, cat in [("raw numeric only", RAW_NUMERIC, []),
                       ("raw numeric + categorical", RAW_NUMERIC, CATEGORICAL),
                       ("+ engineered features", RAW_NUMERIC + ENGINEERED, CATEGORICAL)]:
    model = make_pipeline(build_preprocessor(num, cat), LogisticRegression(max_iter=2000))
    model.fit(train[num + cat], train.churned)
    auc = roc_auc_score(test.churned, model.predict_proba(test[num + cat])[:, 1])
    rows.append({"feature_set": name, "n_inputs": len(num) + len(cat), "test_auc": round(auc, 4)})
heading("Logistic regression, time-based split (train = earliest 80% of signups)")
table(rows)
write_json(out("features_report.json"), rows)
