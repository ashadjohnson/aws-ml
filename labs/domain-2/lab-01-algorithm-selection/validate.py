"""Validate D2-L02-LAB."""
from aws_ml_course.labkit import Checks, read_json

c = Checks("D2-L02-LAB")
if c.file("output/model_comparison.json", hint="run all steps"):
    r = read_json("output/model_comparison.json")
    problems = {p["dataset"]: p["problem"] for p in r["problem_types"]}
    c.require(problems["churn"] == "binary classification" and problems["house prices"] == "regression"
              and problems["sensors"].startswith("unsupervised"), "problem types inferred correctly")
    cv = {x["model"]: x["roc_auc"] for x in r["cross_validation"]}
    c.require(cv["baseline (majority)"] == 0.5, "baseline ROC AUC is 0.5")
    c.require(cv[r["best_model"]] > 0.6, f"best model ({r['best_model']}) clearly beats the baseline")
    rows = r["depth_curve"]["rows"]
    c.require(rows[-1]["train_auc"] > rows[0]["train_auc"] and rows[-1]["val_auc"] < max(x["val_auc"] for x in rows),
              "train AUC rises with depth while validation AUC peaks earlier (overfitting shown)")
    c.require(2 <= r["clustering"]["best_k"] <= 7, "k chosen by silhouette")
c.finish()
