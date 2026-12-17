"""Validate D3-L07-LAB outputs."""
import json
from pathlib import Path

from aws_ml_course.labkit import Checks

c = Checks("D3-L07-LAB")
good, broken = Path("output/validation_retrain.json"), Path("output/validation_broken.json")
if c.file(good, "retrain.asl.json validated", hint="run step 1"):
    c.require(json.loads(good.read_text())["problems"] == [], "retrain.asl.json has no structural problems")
if c.file(broken, "broken.asl.json validated", hint="run step 2"):
    found = " ".join(json.loads(broken.read_text())["problems"])
    for needle, what in [("without Default", "missing Choice Default"), ("missing state", "transition to a missing state"),
                         ("unreachable", "unreachable states"), ("without Catch", ".sync task without Catch")]:
        c.require(needle in found, f"validator caught: {what}")
execs = Path("output/executions.json")
if c.file(execs, "local executions simulated", hint="run step 3"):
    runs = {r["scenario"]: r for r in json.loads(execs.read_text())}
    c.require(all(r["status"] == r["expected"] for r in runs.values()), "every scenario ended as expected")
    c.require(runs.get("throttled-once", {}).get("retries") == 1 and runs["throttled-once"]["status"] == "SUCCEEDED",
              "a transient throttle was retried and the run succeeded")
    kept = runs.get("training-keeps-failing", {})
    c.require(any("-> Catch" in p for p in kept.get("path", [])) and "error" in kept.get("output", {}),
              "exhausted retries were caught and the error kept at $.error")
pm = Path("output/pattern_matches.json")
if c.file(pm, "EventBridge patterns tested", hint="run step 4"):
    data = json.loads(pm.read_text())
    c.require(not data["errors"], "every rule matched exactly the expected events")
    c.require(data["matches"].get("new-raw-data") == ["s3-raw-csv"], "prefix + numeric matching filters non-raw and empty objects")
c.finish()
