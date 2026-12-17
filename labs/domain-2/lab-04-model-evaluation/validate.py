"""Validate D2-L07-LAB."""
from aws_ml_course.labkit import Checks, read_json

c = Checks("D2-L07-LAB")
if c.file("output/evaluation.json", hint="run all steps"):
    r = read_json("output/evaluation.json")
    c.require(all(x["match"] for x in r["classification_metrics"]["rows"]), "hand-written metrics match scikit-learn")
    dummy = r["imbalance"][0]
    c.require(dummy["accuracy"] > 0.95 and dummy["pr_auc"] < 0.1, "majority baseline: high accuracy, near-zero PR AUC")
    t = r["threshold"]
    c.require(t["best"]["threshold"] < 0.5 and t["best"]["cost"] < t["at_0_5"]["cost"], "cost-optimal threshold below 0.5 lowers cost")
    reg = {x["model"]: x for x in r["regression"]}
    c.require(reg["gradient boosting"]["R2"] > 0.5 and abs(reg["mean baseline"]["R2"]) < 0.05, "regression R2: model > 0.5, baseline ~ 0")
    c.require(all(x["RMSE"] >= x["MAE"] for x in r["regression"]), "RMSE >= MAE for every model")
    c.require(set(r["post_training_bias"]) == {"DPPL", "DI", "RD", "AD"}, "post-training bias metrics computed")
    c.require(r["permutation_importance"][0]["auc_drop"] > 0, "permutation importance identifies a useful top feature")
c.finish()
