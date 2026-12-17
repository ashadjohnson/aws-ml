"""SageMaker inference handlers for the fraud model (scikit-learn serving container, Python 3.8+).

The container calls model_fn once, then input_fn -> predict_fn -> output_fn for every request.
Errors carry an HTTP status: 415 for an unsupported content type, 400 for a malformed payload.
The decision threshold comes from inference_config.json in the model directory, or the FRAUD_THRESHOLD
environment variable on the SageMaker Model, so changing it never needs retraining.
Only load model artifacts you created yourself: joblib/pickle can execute code when loaded.
"""
import io
import json
import os

import joblib
import pandas as pd

FEATURES = ["log_amount", "is_night", "distance_km", "far_from_home", "txn_count_24h", "merchant_electronics",
            "merchant_fuel", "merchant_grocery", "merchant_online", "merchant_travel"]
MAX_ROWS = 1000


class InferenceError(ValueError):
    status = 400


class UnsupportedMediaType(InferenceError):
    status = 415


def model_fn(model_dir):
    model = joblib.load(os.path.join(model_dir, "model.joblib"))
    threshold = float(os.environ.get("FRAUD_THRESHOLD", "0.5"))
    cfg_path = os.path.join(model_dir, "inference_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as fh:
            threshold = float(json.load(fh).get("threshold", threshold))
    return {"model": model, "threshold": threshold, "version": os.environ.get("MODEL_VERSION", "1")}


def input_fn(request_body, content_type):
    if isinstance(request_body, bytes):
        request_body = request_body.decode("utf-8")
    content_type = (content_type or "").split(";")[0].strip()
    if not request_body or not request_body.strip():
        raise InferenceError("Empty request body")
    try:
        if content_type == "text/csv":
            df = pd.read_csv(io.StringIO(request_body), header=None)
            if df.shape[1] != len(FEATURES):
                raise InferenceError("Expected {} columns, got {}".format(len(FEATURES), df.shape[1]))
            df.columns = FEATURES
        elif content_type == "application/json":
            payload = json.loads(request_body)
            records = payload.get("instances") if isinstance(payload, dict) else payload
            if not isinstance(records, list) or not records:
                raise InferenceError("JSON body must be a non-empty list or {\"instances\": [...]}")
            if isinstance(records[0], list):
                if any(len(r) != len(FEATURES) for r in records):
                    raise InferenceError("Each instance needs {} values".format(len(FEATURES)))
                df = pd.DataFrame(records, columns=FEATURES)
            else:
                missing = [f for f in FEATURES if f not in records[0]]
                if missing:
                    raise InferenceError("Missing fields: {}".format(", ".join(missing)))
                df = pd.DataFrame(records)[FEATURES]
        else:
            raise UnsupportedMediaType("Unsupported content type '{}'; use text/csv or application/json".format(content_type))
    except (ValueError, KeyError) as exc:
        if isinstance(exc, InferenceError):
            raise
        raise InferenceError("Could not parse the request: {}".format(exc))
    if len(df) > MAX_ROWS:
        raise InferenceError("At most {} rows per request; use batch transform for bulk scoring".format(MAX_ROWS))
    try:
        df = df.astype(float)
    except ValueError:
        raise InferenceError("All features must be numeric")
    return df


def predict_fn(data, model):
    scores = model["model"].predict_proba(data)[:, 1]
    return [{"score": round(float(s), 6), "is_fraud": bool(s >= model["threshold"])} for s in scores]


def output_fn(prediction, accept):
    accept = (accept or "application/json").split(";")[0].strip()
    if accept in ("application/json", "*/*"):
        return json.dumps({"predictions": prediction})
    if accept == "text/csv":
        return "\n".join("{:.6f},{}".format(p["score"], int(p["is_fraud"])) for p in prediction)
    raise UnsupportedMediaType("Unsupported accept type '{}'".format(accept))


def handle(body, content_type, accept, model):
    """One request end to end, the way the container does it. Returns (status, body)."""
    try:
        return 200, output_fn(predict_fn(input_fn(body, content_type), model), accept)
    except InferenceError as exc:
        return exc.status, json.dumps({"error": str(exc)})
