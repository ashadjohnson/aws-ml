"""Validate D3-L02-LAB."""
from pathlib import Path

from aws_ml_course.labkit import Checks, read_json

c = Checks("D3-L02-LAB")
if c.file("output/decision_tests.json", hint="run step 1"):
    d = read_json("output/decision_tests.json")
    c.require(d["passed"] == d["total"], f"decision function passes {d['passed']}/{d['total']} scenarios")
outs = sorted(Path("output/batch/output").glob("*.out")) if Path("output/batch/output").exists() else []
c.require(len(outs) == 3, "batch transform wrote one .out file per input file", "run step 2")
if outs:
    first = outs[0].read_text().splitlines()[0].split(",")
    c.require(first[0].startswith("C") and len(first) == 2, "output joined to input and filtered to [id, prediction]")
if c.file("output/async_summary.json", hint="run step 3"):
    a = read_json("output/async_summary.json")
    c.require(a["failed"] == 2 and a["succeeded"] == 10, "async: 10 successes and 2 error notifications")
    c.require(a["timeline"][0]["HasBacklogWithoutCapacity"] == 1, "scale-out from zero triggered by HasBacklogWithoutCapacity")
c.file("output/cost_estimates.json", "cost estimates written", "run step 4")
if c.file("output/autoscaling.json", hint="run step 4"):
    rows = read_json("output/autoscaling.json")["rows"]
    by_t = {r["target_rpm"]: r for r in rows if r["scale_out_cd_s"] == 60}
    c.require(by_t[300]["instance_hours"] > by_t[900]["instance_hours"], "lower target -> more instance-hours")
    c.require(by_t[300]["overload_minutes"] <= by_t[900]["overload_minutes"], "lower target -> fewer overload minutes")
    c.require("put-scaling-policy" in Path("output/autoscaling_commands.sh").read_text(), "autoscaling CLI commands generated")
c.finish()
