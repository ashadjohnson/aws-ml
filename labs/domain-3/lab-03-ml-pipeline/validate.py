"""Validate D3-L06-LAB."""
import json
from pathlib import Path

from aws_ml_course.labkit import Checks, read_json

c = Checks("D3-L06-LAB")
if c.file("output/experiments.jsonl", "experiment log written", "run steps 1, 2 and 4"):
    runs = [json.loads(l) for l in Path("output/experiments.jsonl").read_text().splitlines()]
    c.require(len(runs) >= 3, f"{len(runs)} pipeline executions logged")
    c.require(any("Process" in r["cache_hits"] for r in runs), "a rerun reused the cached Process step")
    c.require(any(r["status"] == "Failed" and "BelowThreshold" in r.get("failure_reason", "") for r in runs),
              "the quality gate routed a run to the FailStep")
if c.file("output/registry.json", "model registry exists", "run step 1"):
    reg = read_json("output/registry.json")
    versions = reg["versions"]
    c.require(len(versions) >= 2, f"{len(versions)} model versions registered")
    approved = [v for v in versions if v["ModelApprovalStatus"] == "Approved"]
    c.require(len(approved) >= 1, "at least one version approved", "run step 3")
    if approved:
        best = max(versions, key=lambda v: v["Metrics"]["auc"])
        c.require(best["ModelApprovalStatus"] == "Approved", "the best-AUC version is the approved one")
        c.require(all("train_data" in v["Lineage"] for v in versions), "every version records data lineage")
c.finish()
