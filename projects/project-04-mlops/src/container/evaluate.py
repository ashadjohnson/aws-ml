"""SageMaker Processing script (scikit-learn 1.2 container, Python 3.8): score the trained model on the test split and
write evaluation.json. The pipeline's ConditionStep reads metrics.pr_auc.value with JsonGet, and the registered model
package carries the file as its model quality metrics."""
import json
import os
import tarfile

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = os.environ.get("PROCESSING_BASE", "/opt/ml/processing")
FEATURES = ["log_amount", "is_night", "distance_km", "far_from_home", "txn_count_24h", "merchant_electronics",
            "merchant_fuel", "merchant_grocery", "merchant_online", "merchant_travel"]


def main():
    with tarfile.open(os.path.join(BASE, "model", "model.tar.gz")) as tf:
        tf.extractall(os.path.join(BASE, "model"))
    model = joblib.load(os.path.join(BASE, "model", "model.joblib"))
    test = pd.read_csv(os.path.join(BASE, "test", "test.csv"), header=None, names=["is_fraud"] + FEATURES)
    p = model.predict_proba(test[FEATURES])[:, 1]
    report = {"binary_classification_metrics": {
        "pr_auc": {"value": round(float(average_precision_score(test["is_fraud"], p)), 4), "standard_deviation": "NaN"},
        "roc_auc": {"value": round(float(roc_auc_score(test["is_fraud"], p)), 4), "standard_deviation": "NaN"}},
        "test_rows": int(len(test)), "test_frauds": int(test["is_fraud"].sum())}
    report["metrics"] = {"pr_auc": report["binary_classification_metrics"]["pr_auc"]}
    os.makedirs(os.path.join(BASE, "evaluation"), exist_ok=True)
    with open(os.path.join(BASE, "evaluation", "evaluation.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report["metrics"]))


if __name__ == "__main__":
    main()
