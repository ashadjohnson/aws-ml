"""Validate D2-L04-LAB."""
import tarfile
from pathlib import Path

from aws_ml_course.labkit import Checks, read_json

c = Checks("D2-L04-LAB")
c.file("output/data/train/train.csv", "train channel prepared", "run step 1")
c.file("output/data/validation/validation.csv", "validation channel prepared", "run step 1")
if c.file("output/local_runs.json", "local runs recorded", "run step 2"):
    r = read_json("output/local_runs.json")
    c.require(r["good_exit"] == 0 and r["metrics"].get("validation:auc", 0) > 0.6, "metric parsed: validation:auc > 0.6")
    c.require(r["bad_exit"] != 0 and "learning-rate" in r["failure_reason"], "failing run wrote a failure reason")
if c.file("output/model.tar.gz", "model.tar.gz packaged", "run step 3"):
    names = tarfile.open("output/model.tar.gz").getnames()
    c.require("model.joblib" in names, "model.joblib is at the archive root")
if c.file("output/create_training_job.json", "CreateTrainingJob request rendered", "run step 4"):
    req = read_json("output/create_training_job.json")
    sc = req["StoppingCondition"]
    c.require(req["EnableManagedSpotTraining"] and sc["MaxWaitTimeInSeconds"] >= sc["MaxRuntimeInSeconds"],
              "Spot enabled with MaxWait >= MaxRuntime")
    c.require({ch["ChannelName"] for ch in req["InputDataConfig"]} == {"train", "validation"}, "two input channels")
c.finish()
