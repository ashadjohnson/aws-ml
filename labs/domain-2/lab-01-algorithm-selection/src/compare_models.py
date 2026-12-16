"""Step 2 - 5-fold stratified CV of several algorithms with identical folds."""
import time

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from aws_ml_course.labkit import heading, logistic_regression, out, table, write_json
from common import churn_xy

X, y = churn_xy()
models = {
    "baseline (majority)": DummyClassifier(strategy="most_frequent"),
    "logistic regression": make_pipeline(StandardScaler(), logistic_regression(C=1.0)),
    "decision tree (depth 4)": DecisionTreeClassifier(max_depth=4, random_state=0),
    "random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0),
    "gradient boosting (hist)": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, random_state=0),
    "MLP (32, 16)": make_pipeline(StandardScaler(), MLPClassifier((32, 16), alpha=1e-2, learning_rate_init=1e-3, max_iter=150, random_state=0)),
}
try:
    from xgboost import XGBClassifier
    models["XGBoost"] = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                                      eval_metric="auc", n_jobs=2, random_state=0)
except ImportError:
    print("xgboost not installed - skipping (uv pip install xgboost to include it)")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
rows = []
for name, model in models.items():
    t0 = time.perf_counter()
    s = cross_validate(model, X, y, cv=cv, scoring=["roc_auc", "average_precision"], n_jobs=1)
    rows.append({"model": name, "roc_auc": round(s["test_roc_auc"].mean(), 4), "auc_std": round(s["test_roc_auc"].std(), 4),
                 "pr_auc": round(s["test_average_precision"].mean(), 4), "fit_seconds": round(time.perf_counter() - t0, 2)})
heading("5-fold cross-validation on churn (same folds for every model)")
table(rows)
write_json(out("cv_results.json"), rows)
