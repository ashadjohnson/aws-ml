"""Validate capstone P3 outputs."""
import ast
import json
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

from aws_ml_course.labkit import Checks

sys.path.insert(0, "src")
c = Checks("P3")
o = Path("output")

if c.file(o / "model.tar.gz", "model.tar.gz packaged", hint="run step 1"):
    with tarfile.open(o / "model.tar.gz") as tf:
        names = set(tf.getnames())
    c.require({"model.joblib", "inference_config.json", "code/inference.py"} <= names,
              "archive layout: model.joblib and config at the root, handlers in code/")
src = Path("src/inference.py").read_text()
try:
    ast.parse(src, feature_version=(3, 8))
    py38 = True
except SyntaxError:
    py38 = False
c.require(py38 and all(f"def {fn}(" in src for fn in ("model_fn", "input_fn", "predict_fn", "output_fn")),
          "inference.py defines the four handlers and parses as Python 3.8 (the container's runtime)")

if c.file(o / "contract_tests.json", "contract tests ran", hint="run step 2"):
    ct = json.loads((o / "contract_tests.json").read_text())
    c.require(len(ct["cases"]) >= 10 and all(x["pass"] for x in ct["cases"]), "all contract cases pass (200 / 400 / 415)")
    c.require(ct["threshold_consistent"], "is_fraud always equals score >= threshold")

if (o / "model/model.joblib").exists():
    from serve_local import start_background

    srv = start_background()
    base = f"http://127.0.0.1:{srv.server_port}"
    with urllib.request.urlopen(base + "/ping") as r:
        ping = r.status
    try:
        urllib.request.urlopen(urllib.request.Request(base + "/invocations", data=b"x", headers={"Content-Type": "image/png"}))
        bad = 200
    except urllib.error.HTTPError as e:
        bad = e.code
    srv.shutdown()
    c.require(ping == 200 and bad == 415, "local container contract: /ping 200, wrong content type 415")

if c.file(o / "load_test.json", "load test ran", hint="run step 3"):
    lt = json.loads((o / "load_test.json").read_text())
    c.require(all(k in lt["concurrency"][0] for k in ("p50_ms", "p99_ms", "rps")), "latency percentiles and throughput recorded")
    rows = {b["rows_per_request"]: b["rows_per_s"] for b in lt["batching"]}
    c.require(rows[max(rows)] > 10 * rows[1], "batching multiplies rows per second")

if c.file(o / "deployment_decisions.json", "deployment options compared", hint="run step 4"):
    d = {x["scenario"]: x["choice"] for x in json.loads((o / "deployment_decisions.json").read_text())}
    c.require(d == {"card authorisation": "real-time", "merchant onboarding": "serverless",
                    "monthly portfolio rescoring": "batch transform", "chargeback investigation": "async (scale to 0)"},
              "each traffic pattern gets the right inference option")
if c.file(o / "autoscaling.json", "auto scaling configuration written", hint="run step 4"):
    a = json.loads((o / "autoscaling.json").read_text())
    cfg = a["target_tracking_policy"]["TargetTrackingScalingPolicyConfiguration"]
    c.require(cfg["PredefinedMetricSpecification"]["PredefinedMetricType"] == "SageMakerVariantInvocationsPerInstance"
              and cfg["ScaleInCooldown"] > cfg["ScaleOutCooldown"] and a["scheduled_actions"],
              "target tracking on InvocationsPerInstance, slow scale-in, scheduled floor")

if c.file(o / "mme_simulation.json", "multi-model endpoint simulation ran", hint="run step 5"):
    m = json.loads((o / "mme_simulation.json").read_text())["results"]
    by = {}
    for r in m:
        by.setdefault(r["traffic"], []).append(r["hit_ratio"])
    c.require(all(v == sorted(v) for v in by.values()) and by["highly skewed"][1] > by["uniform"][1] + 0.3,
              "bigger cache and skewed traffic raise the MME hit ratio")

if c.file(o / "rollout_simulation.json", "rollout simulation ran", hint="run step 6"):
    r = json.loads((o / "rollout_simulation.json").read_text())
    res = {(x["release"][:6], x["strategy"]): x for x in r["results"]}
    c.require(all(x["outcome"] == "rolled back" for k, x in res.items() if k[0] == "v2 bad")
              and all(x["outcome"] == "completed" for k, x in res.items() if k[0] == "v2 goo"),
              "alarms roll back the bad release and let the good one finish")
    c.require(res[("v2 bad", "canary 10%")]["failed_requests"] < res[("v2 bad", "all at once")]["failed_requests"] / 3,
              "canary limits the blast radius of a bad release")
    c.require("AutoRollbackConfiguration" in r["deployment_config"], "UpdateEndpoint DeploymentConfig with auto-rollback alarms")
c.finish()
