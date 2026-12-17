"""Step 3 - bias/variance: train vs validation AUC as tree depth grows."""
from sklearn.model_selection import validation_curve
from sklearn.tree import DecisionTreeClassifier

from aws_ml_course.labkit import heading, out, table, write_json
from common import churn_xy

X, y = churn_xy()
depths = [1, 2, 3, 4, 6, 8, 12, 16, 24]
train, val = validation_curve(DecisionTreeClassifier(random_state=0), X, y, param_name="max_depth",
                              param_range=depths, cv=5, scoring="roc_auc")
rows = []
best_val = val.mean(1).max()
for d, tr, va in zip(depths, train.mean(1), val.mean(1)):
    if tr - va > 0.10:
        diag = "overfit (high variance)"
    elif va < best_val - 0.02:
        diag = "underfit (high bias)"
    else:
        diag = "good fit"
    rows.append({"max_depth": d, "train_auc": round(tr, 4), "val_auc": round(va, 4), "gap": round(tr - va, 4),
                 "diagnosis": diag})
best = max(rows, key=lambda r: r["val_auc"])
heading("Decision tree depth sweep")
table(rows)
print(f"\nbest validation AUC at max_depth={best['max_depth']}; deeper trees memorize noise.")
write_json(out("depth_curve.json"), {"rows": rows, "best_depth": best["max_depth"]})
