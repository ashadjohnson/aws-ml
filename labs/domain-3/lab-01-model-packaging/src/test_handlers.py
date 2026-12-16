"""Step 3 - unit tests for the handlers (no server, no AWS)."""
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, "src")
import inference  # noqa: E402

from aws_ml_course.labkit import heading, write_json  # noqa: E402

model = inference.model_fn("output/model")
csv_body = Path("output/sample.csv").read_text()


def test_csv_roundtrip():
    df = inference.input_fn(csv_body, "text/csv")
    assert list(df.columns) == inference.FEATURES and len(df) == 5
    body = inference.output_fn(inference.predict_fn(df, model), "application/json")
    preds = json.loads(body)["predictions"]
    assert len(preds) == 5 and all(0 <= p <= 1 for p in preds)


def test_json_records_and_lists():
    rec = {"tenure_months": 3, "monthly_fee": 69.0, "usage_hours": 2.0, "support_calls": 6,
           "plan": "premium", "region": "us-east", "channel": "partner"}
    a = inference.input_fn(json.dumps({"instances": [rec]}), "application/json")
    b = inference.input_fn(json.dumps([list(rec.values())]), "application/json")
    assert a.equals(b)
    assert inference.predict_fn(a, model)[0] > 0.3          # short tenure, many calls -> risky


def test_unknown_category_and_missing_value():
    df = inference.input_fn("12,39.0,,1,enterprise,mars,web", "text/csv")
    p = inference.predict_fn(df, model)
    assert 0 <= p[0] <= 1                                    # imputer + handle_unknown='ignore'


def test_csv_output():
    body = inference.output_fn([0.25, 0.5], "text/csv")
    assert body == "0.250000\n0.500000" and inference.response_content_type("text/csv") == "text/csv"


def test_bad_content_type():
    try:
        inference.input_fn("x", "application/x-parquet")
    except inference.UnsupportedMediaType as e:
        assert e.status == 415
    else:
        raise AssertionError("expected UnsupportedMediaType")


results = {}
heading("Handler tests")
for name, fn in list(globals().items()):
    if name.startswith("test_") and callable(fn):
        try:
            fn()
            results[name] = "passed"
            print(f"  PASS {name}")
        except Exception:
            results[name] = "failed"
            print(f"  FAIL {name}\n{traceback.format_exc()}")
write_json("output/handler_tests.json", results)
sys.exit(0 if all(v == "passed" for v in results.values()) else 1)
