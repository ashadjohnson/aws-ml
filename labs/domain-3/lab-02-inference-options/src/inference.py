"""Minimal handlers for the serverless step: numeric CSV in, probabilities out."""
import io
import json
import os

import joblib
import pandas as pd

FEATURES = ["tenure_months", "monthly_fee", "usage_hours", "support_calls"]


def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(body, content_type):
    if content_type != "text/csv":
        raise ValueError(f"Unsupported content type {content_type}")
    body = body.decode() if isinstance(body, bytes) else body
    return pd.read_csv(io.StringIO(body), header=None, names=FEATURES)


def predict_fn(data, model):
    return model.predict_proba(data)[:, 1]


def output_fn(prediction, accept):
    return json.dumps({"predictions": [round(float(p), 6) for p in prediction]})
