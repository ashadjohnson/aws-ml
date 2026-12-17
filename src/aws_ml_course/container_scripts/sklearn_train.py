"""Generic scikit-learn training script for the SageMaker scikit-learn container (script mode).

Hyperparameters (all strings, as SageMaker passes them):
  target          name of the label column (CSV with header), or "0" for label-first headerless CSV
  numeric         comma-separated numeric feature names (headerless: f1..fn are generated)
  categorical     comma-separated categorical feature names (may be empty)
  model           logistic | hgb
  params          JSON object of estimator parameters
Writes model.joblib to SM_MODEL_DIR. Compatible with Python 3.8+ and scikit-learn 1.2.
"""
import argparse
import json
import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="0")
    ap.add_argument("--numeric", default="")
    ap.add_argument("--categorical", default="")
    ap.add_argument("--model", default="logistic")
    ap.add_argument("--params", default="{}")
    a = ap.parse_args()
    train_dir = os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train")
    files = [os.path.join(train_dir, f) for f in sorted(os.listdir(train_dir)) if f.endswith(".csv")]
    numeric = [c for c in a.numeric.split(",") if c]
    categorical = [c for c in a.categorical.split(",") if c]
    if a.target == "0":
        df = pd.concat([pd.read_csv(f, header=None) for f in files], ignore_index=True)
        df.columns = ["label"] + numeric + categorical
        target = "label"
    else:
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        target = a.target
    steps = [("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric)]
    if categorical:
        steps.append(("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                                           OneHotEncoder(handle_unknown="ignore")), categorical))
    params = json.loads(a.params)
    estimator = HistGradientBoostingClassifier(**params) if a.model == "hgb" else LogisticRegression(max_iter=2000, **params)
    pipe = Pipeline([("prep", ColumnTransformer(steps)), ("model", estimator)])
    pipe.fit(df[numeric + categorical], df[target])
    model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
    joblib.dump(pipe, os.path.join(model_dir, "model.joblib"))
    print("trained {} on {} rows; saved {}/model.joblib".format(a.model, len(df), model_dir))


if __name__ == "__main__":
    main()
