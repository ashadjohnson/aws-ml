"""Validate D4-L05-LAB outputs."""
import json
from pathlib import Path

from aws_ml_course.labkit import Checks

c = Checks("D4-L05-LAB")
o = Path("output")
if c.file(o / "lint_report.json", "policies linted", hint="run step 1"):
    rep = json.loads((o / "lint_report.json").read_text())
    errors = lambda name: [f for f in rep.get(name, []) if f["severity"] == "ERROR"]
    c.require(len(errors("broad-execution-role")) >= 4, "broad execution role flagged (wildcards, PassRole on *)")
    c.require(any("Principal '*'" in f["finding"] for f in errors("bucket-policy-public")), "public bucket policy flagged")
    c.require(any("NotAction" in f["finding"] for f in errors("bucket-policy-public")), "Allow + NotAction flagged")
    c.require(rep.get("scoped-execution-role") == [], "scoped execution role is clean")
if c.file(o / "evaluations.json", "access questions evaluated", hint="run step 2"):
    ev = json.loads((o / "evaluations.json").read_text())
    c.require(len(ev) >= 10 and all(e["correct"] for e in ev), f"all {len(ev)} access decisions match the expected answers")
    c.require(any(e["decision"] == "ExplicitDeny" and "boundary" in e["reason"] for e in ev), "permission boundary deny demonstrated")
if c.file(o / "generated_policy.json", "least-privilege policy generated", hint="run step 3"):
    pol = json.loads((o / "generated_policy.json").read_text())
    actions = [a for st in pol["Statement"] for a in (st["Action"] if isinstance(st["Action"], list) else [st["Action"]])]
    c.require(not any(a.endswith("*") for a in actions), "generated policy has no wildcard actions")
    summary = json.loads((o / "generation_summary.json").read_text())
    c.require(summary["lint_findings"] == [], "generated policy passes the linter")
c.file(o / "cloudtrail.jsonl", "simulated CloudTrail log written", hint="run step 3")
c.finish()
