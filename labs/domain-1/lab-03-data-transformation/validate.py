"""Validate D1-L04-LAB."""
from pathlib import Path

from aws_ml_course.labkit import Checks, read_json

c = Checks("D1-L04-LAB")
if c.file("output/quality_report.json", "quality report written", "run all steps"):
    r = read_json("output/quality_report.json")
    c.require(len(r["raw_validation_failed_rules"]) >= 4, f"raw data fails >= 4 rules ({len(r['raw_validation_failed_rules'])})")
    c.require(not r["clean_validation_failed_rules"], "cleaned test data passes every rule")
    s = r["cleaning_stats"]
    c.require(s["fitted_until"] <= s["split_cutoff"], "cleaning statistics fitted on the training period only")
    det = {d["detector"]: d for d in r["outlier_detectors"]}
    c.require(det["IQR 1.5 on log1p"]["recall"] >= 0.9, "log-space IQR recovers >= 90% of injected outliers")
    c.require(det["IQR 1.5 on log1p"]["precision"] > det["IQR 1.5 (raw)"]["precision"],
              "log-space IQR is more precise than raw IQR on skewed data")
c.require(Path("output/clean_train.csv").exists() and "usage_hours_was_missing" in Path("output/clean_train.csv").read_text().splitlines()[0],
          "missing-value indicator columns added")
c.finish()
