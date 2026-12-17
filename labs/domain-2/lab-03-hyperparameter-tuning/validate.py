"""Validate D2-L05-LAB."""
import json
from pathlib import Path

from aws_ml_course.labkit import Checks, read_json

c = Checks("D2-L05-LAB")
if c.file("output/validation_curve.json", hint="run step 1"):
    rows = read_json("output/validation_curve.json")["rows"]
    c.require(rows[-1]["gap"] > rows[0]["gap"], "train/validation gap grows with depth (variance)")
c.file("output/learning_curve.json", "learning curve computed", "run step 2")
if c.file("output/search_compare.json", hint="run step 3"):
    s = {r["strategy"]: r for r in read_json("output/search_compare.json")}
    c.require(s["random (n_iter=12)"]["candidates"] < s["grid"]["candidates"], "random search evaluated fewer candidates than grid")
    c.require(s["random (n_iter=12)"]["best_auc"] >= s["grid"]["best_auc"] - 0.02, "random search within 0.02 AUC of grid")
    c.require(s["successive halving"]["work_rows_x_fits"] < s["grid"]["work_rows_x_fits"],
              "successive halving spent less compute than grid search")
    trials = Path("output/trials.jsonl").read_text().splitlines()
    c.require(len(trials) >= 45 and "mean_auc" in json.loads(trials[0]), f"{len(trials)} trials recorded in trials.jsonl")
if c.file("output/regularization.json", hint="run step 4"):
    r = read_json("output/regularization.json")
    l1 = min(x["nonzero_coefs"] for x in r if x["penalty"] == "l1")
    l2 = min(x["nonzero_coefs"] for x in r if x["penalty"] == "l2")
    c.require(l1 < l2, f"L1 produces sparse models ({l1} non-zero) while L2 keeps {l2}")
if c.file("output/tuning_config.json", hint="run step 5"):
    t = read_json("output/tuning_config.json")["HyperParameterTuningJobConfig"]
    c.require(t["HyperParameterTuningJobObjective"]["MetricName"] == "validation:auc", "AMT objective is validation:auc")
    c.require(t["ParameterRanges"]["ContinuousParameterRanges"][0]["ScalingType"] == "Logarithmic",
              "learning rate searched on a log scale")
c.finish()
