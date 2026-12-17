"""Validate capstone P2 outputs."""
import json
from pathlib import Path

from aws_ml_course.labkit import Checks

c = Checks("P2")
o = Path("output")
c.file(o / "data/train.csv", "training data prepared", hint="run step 1")
runs = [json.loads(l) for l in (o / "experiments.jsonl").read_text().splitlines()] if (o / "experiments.jsonl").exists() else []
c.require(len({r["name"] for r in runs if r["stage"] == "baseline"}) >= 4, "4 baseline runs logged")
c.require(sum(r["stage"] == "tuning" for r in runs) >= 20, "20+ tuning trials logged")
c.require(len({r["data_hash"] for r in runs}) == 1 and bool(runs), "every run records the same data hash (reproducible)")
if c.file(o / "evaluation.json", "final evaluation written", hint="run step 4"):
    ev = json.loads((o / "evaluation.json").read_text())
    c.require(ev["test"]["pr_auc"] > 5 * 0.022, "test PR-AUC far above the 2% random baseline")
    c.require(ev["test_at_threshold"]["cost"] < ev["flag_nothing_cost"], "cost-optimal threshold beats flagging nothing")
    c.require(ev["test_at_threshold"]["cost"] <= ev["test_at_0_5"]["cost"], "tuned threshold costs no more than the default 0.5")
    c.require(len(ev["subgroups"]) >= 4 and len(ev["importance"]) == 10, "subgroup and importance analysis present")
c.file(o / "model/model.joblib", "model artifact saved", hint="run step 4")
if c.file(o / "registry.json", "model registered", hint="run step 5"):
    v = json.loads((o / "registry.json").read_text())["versions"][-1]
    c.require(v["status"] == "PendingManualApproval" and v["data_hash"], "registered version is pending approval with lineage")
c.file(o / "model_card.md", "model card written", hint="run step 5")
c.finish()
