"""Script-mode training script. Runs unchanged locally and inside a SageMaker training container.

SageMaker contract:
  hyperparameters -> command-line arguments (--learning-rate 0.05)
  SM_CHANNEL_<NAME> -> /opt/ml/input/data/<name>   (input channels)
  SM_MODEL_DIR      -> /opt/ml/model               (packaged into model.tar.gz after the job)
  SM_OUTPUT_DIR     -> /opt/ml/output              (write 'failure' here to explain errors)
  stdout            -> CloudWatch Logs; MetricDefinitions regexes turn lines into metrics
"""
import argparse
import json
import os
import sys
import traceback

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--learning-rate", type=float, default=0.1)
    p.add_argument("--max-iter", type=int, default=200)
    p.add_argument("--max-depth", type=int, default=None)
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "output/model"))
    p.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "output/data/train"))
    p.add_argument("--validation", default=os.environ.get("SM_CHANNEL_VALIDATION", "output/data/validation"))
    return p.parse_args()


def load(channel_dir):
    files = [f for f in os.listdir(channel_dir) if f.endswith(".csv")]
    df = pd.concat(pd.read_csv(os.path.join(channel_dir, f)) for f in files)
    return df.drop(columns=["churned"]), df["churned"]


def main():
    args = parse_args()
    if args.learning_rate <= 0:
        raise ValueError(f"learning-rate must be > 0, got {args.learning_rate}")
    X_tr, y_tr = load(args.train)
    X_va, y_va = load(args.validation)
    model = HistGradientBoostingClassifier(learning_rate=args.learning_rate, max_iter=args.max_iter,
                                           max_depth=args.max_depth, early_stopping=True, random_state=0)
    model.fit(X_tr, y_tr)
    auc = roc_auc_score(y_va, model.predict_proba(X_va)[:, 1])
    print(f"train:auc={roc_auc_score(y_tr, model.predict_proba(X_tr)[:, 1]):.4f}")
    print(f"validation:auc={auc:.4f}")
    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(args.model_dir, "model.joblib"))
    with open(os.path.join(args.model_dir, "metrics.json"), "w") as f:
        json.dump({"validation_auc": auc, "n_iter": int(model.n_iter_), "features": list(X_tr.columns)}, f)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        out_dir = os.environ.get("SM_OUTPUT_DIR", "/opt/ml/output")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "failure"), "w") as f:     # shown as FailureReason
            f.write(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        sys.exit(1)
