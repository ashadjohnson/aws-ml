"""Validate D4-L01-LAB outputs."""
import json
from pathlib import Path

from aws_ml_course.labkit import Checks

c = Checks("D4-L01-LAB")
o = Path("output")
if c.file(o / "constraints.json", "baseline constraints suggested", hint="run step 2"):
    cons = json.loads((o / "constraints.json").read_text())
    c.require(len(cons["features"]) == 8 and "monitoring_config" in cons, "constraints cover 8 features with a monitoring_config")
c.file(o / "statistics.json", "baseline statistics written", hint="run step 2")
stable, drift = o / "window_stable/constraint_violations.json", o / "window_drift/constraint_violations.json"
if c.file(stable, "stable window checked", hint="run step 3") and c.file(drift, "drifted window checked", hint="run step 3"):
    c.require(json.loads(stable.read_text())["violations"] == [], "stable window has no violations (no false alarms)")
    kinds = {(v["feature_name"], v["constraint_check_type"]) for v in json.loads(drift.read_text())["violations"]}
    for feat, kind in [("usage_hours", "baseline_drift_check"), ("support_calls", "baseline_drift_check"),
                       ("plan", "categorical_values_check"), ("age", "completeness_check"), ("monthly_fee", "range_check")]:
        c.require((feat, kind) in kinds, f"drifted window: {kind} on {feat}")
rep = o / "drift_report.json"
if c.file(rep, "drift report written", hint="run step 3"):
    top = json.loads(rep.read_text())["window_drift"]["features"][0]
    c.require(top["severity"] == "major", f"most drifted feature ({top['feature']}) ranked major")
c.file(o / "monitoring_schedule_request.json", "Model Monitor schedule request rendered", hint="run step 4")
c.finish()
