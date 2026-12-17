"""Contract tests for the handlers: what the endpoint accepts, returns and rejects - before any deployment."""
import json
import sys

from common import FEATURES, MODEL_DIR, test_rows

sys.path.insert(0, "src")
import inference  # noqa: E402

from aws_ml_course.labkit import out, table, write_json  # noqa: E402


def main():
    model = inference.model_fn(str(MODEL_DIR))
    rows = test_rows(5)[FEATURES]
    csv_body = rows.to_csv(header=False, index=False)
    cases = [
        ("CSV in, JSON out", csv_body, "text/csv", "application/json", 200),
        ("CSV in, CSV out", csv_body, "text/csv", "text/csv", 200),
        ("JSON records", json.dumps(rows.to_dict(orient="records")), "application/json", "application/json", 200),
        ("JSON instances (lists)", json.dumps({"instances": rows.values.tolist()}), "application/json", "*/*", 200),
        ("content type with charset", csv_body, "text/csv; charset=utf-8", "application/json", 200),
        ("unsupported content type", csv_body, "application/x-parquet", "application/json", 415),
        ("unsupported accept", csv_body, "text/csv", "application/xml", 415),
        ("wrong column count", "1,2,3\n", "text/csv", "application/json", 400),
        ("missing JSON field", json.dumps([{"log_amount": 3.2}]), "application/json", "application/json", 400),
        ("non-numeric value", csv_body.replace(csv_body.split(",")[0], "abc", 1), "text/csv", "application/json", 400),
        ("empty body", "", "text/csv", "application/json", 400),
        ("too many rows", (csv_body * 201), "text/csv", "application/json", 400),
    ]
    results = []
    for name, body, ctype, accept, expected in cases:
        status, response = inference.handle(body, ctype, accept, model)
        results.append({"case": name, "expected": expected, "status": status, "pass": status == expected,
                        "response": response[:70].replace("\n", " | ")})
    table(results, ["case", "expected", "status", "pass", "response"])
    status, body = inference.handle(csv_body, "text/csv", "application/json", model)
    preds = json.loads(body)["predictions"]
    consistent = all(p["is_fraud"] == (p["score"] >= model["threshold"]) for p in preds) and len(preds) == len(rows)
    print(f"\nthreshold applied consistently: {consistent} | {sum(r['pass'] for r in results)}/{len(results)} cases pass")
    write_json(out("contract_tests.json"), {"cases": results, "threshold_consistent": consistent})
    sys.exit(0 if all(r["pass"] for r in results) and consistent else 1)


if __name__ == "__main__":
    main()
