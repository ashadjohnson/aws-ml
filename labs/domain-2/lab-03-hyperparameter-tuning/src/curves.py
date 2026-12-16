"""Steps 1-2 - validation curve (model complexity) and learning curve (data size)."""
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import learning_curve, validation_curve

from aws_ml_course.labkit import heading, out, table, write_json
from common import churn_xy

X, y = churn_xy()
model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0)
if sys.argv[1] == "validation":
    depths = [2, 3, 4, 6, 8, 12, None]
    tr, va = validation_curve(model, X, y, param_name="max_depth", param_range=depths, cv=4, scoring="roc_auc")
    rows = [{"max_depth": str(d), "train_auc": round(t, 4), "val_auc": round(v, 4), "gap": round(t - v, 4)}
            for d, t, v in zip(depths, tr.mean(1), va.mean(1))]
    heading("Validation curve: random forest max_depth")
    table(rows)
    best = max(rows, key=lambda r: r["val_auc"])
    print(f"\nbest max_depth={best['max_depth']}; large gaps = high variance (regularize: limit depth, min_samples_leaf)")
    write_json(out("validation_curve.json"), {"rows": rows, "best": best["max_depth"]})
else:
    sizes, tr, va = learning_curve(RandomForestClassifier(n_estimators=100, max_depth=6, n_jobs=-1, random_state=0),
                                   X, y, train_sizes=np.linspace(0.1, 1.0, 6), cv=4, scoring="roc_auc")
    rows = [{"train_rows": int(s), "train_auc": round(t, 4), "val_auc": round(v, 4)} for s, t, v in zip(sizes, tr.mean(1), va.mean(1))]
    heading("Learning curve (max_depth=6)")
    table(rows)
    gain = rows[-1]["val_auc"] - rows[-2]["val_auc"]
    verdict = "more data still helps" if gain > 0.01 else "curve has flattened - more data helps little; try better features"
    print(f"\nlast step gain {gain:+.4f}: {verdict}")
    write_json(out("learning_curve.json"), {"rows": rows, "last_gain": gain, "verdict": verdict})
