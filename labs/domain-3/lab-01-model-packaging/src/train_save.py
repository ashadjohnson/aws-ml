"""Step 1 - preprocessing + model in ONE pipeline, so serving cannot drift from training."""
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from aws_ml_course.datasets import make_churn
from aws_ml_course.labkit import heading, out, write_json

import sys
sys.path.insert(0, "src")
from inference import FEATURES  # noqa: E402

df = make_churn(n=6000, seed=99).drop_duplicates("customer_id")
num, cat = FEATURES[:4], FEATURES[4:]
pipe = Pipeline([
    ("prep", ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                              OneHotEncoder(handle_unknown="ignore")), cat)])),
    ("model", LogisticRegression(max_iter=2000)),
])
tr, te = train_test_split(df, test_size=0.25, random_state=0, stratify=df.churned)
pipe.fit(tr[FEATURES], tr.churned)
auc = roc_auc_score(te.churned, pipe.predict_proba(te[FEATURES])[:, 1])
joblib.dump(pipe, out("model", "model.joblib"))
te[FEATURES].head(5).to_csv(out("sample.csv"), index=False, header=False)
write_json(out("model", "metadata.json"), {"features": FEATURES, "test_auc": round(auc, 4)})
heading("Model")
print(f"test ROC AUC {auc:.4f}; saved output/model/model.joblib and output/sample.csv (5 rows, no header)")
