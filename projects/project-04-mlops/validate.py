"""Validate capstone P4 outputs."""
import json
from pathlib import Path

from aws_ml_course.labkit import Checks

c = Checks("P4")
o = Path("output")
runs = [json.loads(l) for l in (o / "executions.jsonl").read_text().splitlines()] if (o / "executions.jsonl").exists() else []
c.require(len(runs) >= 5, "5+ pipeline executions recorded", hint="run steps 1, 6, 7 and 8")
ok = [r for r in runs if r["status"] == "Succeeded"]
c.require(any(r["month"] == 1 for r in ok) and any(r["month"] == 2 for r in ok), "months 1 and 2 retrained and registered")
c.require(any(r["inject"] == "drift" and r["status"] == "Succeeded" and any(v > 0.25 for v in r["drift"].values()) for r in runs),
          "drift month: PSI alert raised and the challenger retrained on the new data")
c.require(any(r["inject"] == "label_bug" and r["status"] == "Failed" and r["steps"][-2]["name"] == "Condition" for r in runs),
          "label bug stopped at the Condition step (not registered)")
c.require(any(r["inject"] == "schema" and r["status"] == "Failed" and r["steps"][0]["name"] == "DataQuality"
              and r["steps"][0]["status"] == "Failed" for r in runs), "schema change stopped at DataQuality")
c.require(all(r["champion"] for r in ok if r["month"] > 1), "challengers compared with the champion on the same holdout")
if c.file(o / "registry.json", "registry written", hint="run step 1"):
    versions = json.loads((o / "registry.json").read_text())["versions"]
    c.require(all(v["data_hash"] and v["code_hash"] and v["execution_id"] for v in versions), "every version has lineage (data, code, execution)")
    approved = [v for v in versions if v["status"] == "Approved"]
    c.require(len(approved) >= 2 and all(v["history"][-1]["by"] for v in approved), "2+ versions approved by a named reviewer")
if c.file(o / "orchestration.json", "orchestration checks ran", hint="run step 3"):
    orch = json.loads((o / "orchestration.json").read_text())
    c.require(not orch["asl_problems"] and all(e["ok"] for e in orch["executions"]), "state machine valid; 5 simulated executions behave")
    routing = {r["event"]: r for r in orch["routing"]}
    c.require(routing["s3-new-month"]["new-data -> Step Functions"] == "MATCH" and routing["s3-empty-marker"]["new-data -> Step Functions"] == "-"
              and routing["model-pending"]["model-approved -> CI/CD"] == "-", "EventBridge rules match only what they should")
if c.file(o / "prompt_regression.json", "prompt regression ran", hint="run step 4"):
    pr = json.loads((o / "prompt_regression.json").read_text())
    c.require(pr["verdict"] == "BLOCK" and pr["current"]["summary"]["pass_rate"] == 1.0, "release prompt passes; regressed candidate blocked")
if c.file(o / "ci_report.json", "CI checks ran", hint="run step 5"):
    c.require(all(r["ok"] for r in json.loads((o / "ci_report.json").read_text())), "all CI checks pass")
deps = [json.loads(l) for l in (o / "deployments.jsonl").read_text().splitlines()] if (o / "deployments.jsonl").exists() else []
c.require(any(d["stage"] == "ManualApproval" and not d["ok"] for d in deps), "a release waited at the manual production gate")
prod = o / "environments/prod/manifest.json"
if c.file(prod, "a model is in production", hint="run steps 5 and 7"):
    m = json.loads(prod.read_text())
    c.require(m["version"] >= 2 and m["previous_version"] is not None, "production upgraded with the previous version kept for rollback")
c.finish()
