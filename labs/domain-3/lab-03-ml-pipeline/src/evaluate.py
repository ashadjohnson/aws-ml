"""Evaluation step: score the model on the test split and write evaluation.json (read by the condition step)."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score


def run(model_path: str, test_csv: str, output_dir: Path) -> dict:
    model = joblib.load(model_path)
    test = pd.read_csv(test_csv)
    p = model.predict_proba(test.drop(columns="churned"))[:, 1]
    report = {"metrics": {"auc": {"value": round(float(roc_auc_score(test.churned, p)), 4)},
                          "accuracy": {"value": round(float(accuracy_score(test.churned, p >= 0.5)), 4)}}}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation.json").write_text(json.dumps(report, indent=2))
    return {"evaluation": str(output_dir / "evaluation.json")}
