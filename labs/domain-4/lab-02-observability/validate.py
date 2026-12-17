"""Validate D4-L03-LAB outputs."""
import json
from pathlib import Path

from aws_ml_course.labkit import Checks

c = Checks("D4-L03-LAB")
o = Path("output")
log = o / "logs/inference.log"
if c.file(log, "EMF log written", hint="run step 1"):
    first = json.loads(log.read_text().splitlines()[0])
    c.require("CloudWatchMetrics" in first.get("_aws", {}), "log lines are valid EMF (_aws.CloudWatchMetrics)")
if c.file(o / "metrics.json", "5-minute metrics computed", hint="run step 2"):
    series = json.loads((o / "metrics.json").read_text())["series"]
    before = [s for s in series if s["versions"] == "v7"]
    after = [s for s in series if s["versions"] == "v8"]
    med = lambda xs: sorted(xs)[len(xs) // 2]
    c.require(bool(before and after) and med([s["p99_ms"] for s in before]) < 300 < med([s["p99_ms"] for s in after]),
              "p99 latency regression visible after the v8 deployment (median of 5-minute p99s)")
if c.file(o / "insights.json", "Logs Insights queries run", hint="run step 3"):
    ins = json.loads((o / "insights.json").read_text())
    top = ins["errors_by_type_and_version"]["rows"][0]
    c.require(top["errorType"] == "ValueError" and top["ModelVersion"] == "v8", "top error isolated to ValueError on v8")
    c.require(ins["latency_of_successful_v8"]["rows"][0]["p99_ok"] < 300, "successful v8 requests are not slow")
rep = o / "incident_report.json"
if c.file(rep, "incident report written", hint="run step 4"):
    r = json.loads(rep.read_text())
    c.require(r["root_cause"]["errorType"] == "ValueError", "root cause identified")
    c.require(r["detection_minutes_after_deploy"] <= 15, f"composite alarm paged within 15 minutes ({r['detection_minutes_after_deploy']} min)")
    c.require("ALARM" not in r["alarm_states"]["page-oncall"][: len(r["alarm_states"]["page-oncall"]) // 2],
              "composite alarm stayed quiet before the deployment (no page for background noise)")
c.finish()
