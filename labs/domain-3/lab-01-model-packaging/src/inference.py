"""SageMaker inference handlers for the scikit-learn serving container.

The container imports this module and calls:
  model_fn(model_dir)                 once at startup
  input_fn(body, content_type)        per request: deserialize
  predict_fn(data, model)             per request: predict
  output_fn(prediction, accept)       per request: serialize
Only load model artifacts you created yourself: joblib/pickle can execute code when loaded.
"""
import io
import json
import os

import joblib
import pandas as pd

FEATURES = ["tenure_months", "monthly_fee", "usage_hours", "support_calls", "plan", "region", "channel"]


class UnsupportedMediaType(ValueError):
    status = 415


def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(request_body, content_type):
    if isinstance(request_body, bytes):
        request_body = request_body.decode("utf-8")
    if content_type == "application/json":
        payload = json.loads(request_body)
        records = payload["instances"] if isinstance(payload, dict) else payload
        if records and isinstance(records[0], list):
            return pd.DataFrame(records, columns=FEATURES)
        return pd.DataFrame(records)[FEATURES]
    if content_type == "text/csv":
        return pd.read_csv(io.StringIO(request_body), header=None, names=FEATURES)
    raise UnsupportedMediaType(f"Unsupported content type {content_type}; use text/csv or application/json")


def predict_fn(data, model):
    return model.predict_proba(data)[:, 1]


def response_content_type(accept):
    return "text/csv" if accept == "text/csv" else "application/json"


def output_fn(prediction, accept):
    if accept in ("application/json", "*/*", None):
        return json.dumps({"predictions": [round(float(p), 6) for p in prediction]})
    if accept == "text/csv":
        return "\n".join(f"{float(p):.6f}" for p in prediction)
    raise UnsupportedMediaType(f"Unsupported accept type {accept}")
