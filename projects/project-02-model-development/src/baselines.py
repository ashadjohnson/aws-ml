"""Train baseline candidates on the training split and compare them on validation (experiment-logged)."""
import time

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aws_ml_course.labkit import logistic_regression, table
from common import load, log_run, scores


def candidates():
    return {
        "majority_class": DummyClassifier(strategy="prior"),
        "logistic_regression": make_pipeline(StandardScaler(), logistic_regression(C=1.0, class_weight="balanced")),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=0),
        "gradient_boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                                            random_state=0),
    }


def main():
    X, y = load("train")
    Xv, yv = load("validation")
    rows = []
    for name, model in candidates().items():
        t = time.time()
        model.fit(X, y)
        m = scores(yv, model.predict_proba(Xv)[:, 1]) | {"train_seconds": round(time.time() - t, 2)}
        log_run(name, {k: str(v) for k, v in model.get_params(deep=False).items() if not callable(v)}, m, "baseline")
        rows.append({"model": name, **m})
    rows.sort(key=lambda r: -r["pr_auc"])
    table(rows, ["model", "pr_auc", "roc_auc", "train_seconds"], floatfmt=".4f")
    print(f"\nvalidation fraud rate {np.mean(yv):.2%}: PR-AUC of a random model equals that rate; ROC-AUC 0.5.")
    print(f"best baseline: {rows[0]['model']} (logged to output/experiments.jsonl)")


if __name__ == "__main__":
    main()
