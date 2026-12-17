"""Validate D1-L06-LAB."""
from aws_ml_course.labkit import Checks, read_json

c = Checks("D1-L06-LAB")
if c.file("output/features_report.json", hint="run step 1"):
    r = {x["feature_set"]: x["test_auc"] for x in read_json("output/features_report.json")}
    c.require(r["+ engineered features"] >= r["raw numeric only"], "engineered features do not hurt AUC")
if c.file("output/selection.json", hint="run step 2"):
    s = read_json("output/selection.json")
    c.require("noise_1" in s["dropped"] and "noise_2" in s["dropped"], "pure-noise features were not selected")
    c.require(s["auc_selected"] >= s["auc_all"] - 0.01, "selected subset keeps AUC within 0.01 of all features")
if c.file("output/leakage.json", hint="run step 3"):
    l = {x["features"]: x["test_auc"] for x in read_json("output/leakage.json")}
    c.require(l["+ tickets_all_time (LEAKY)"] > l["+ tickets_to_date (point-in-time)"] + 0.05,
              "leaky feature inflates AUC by > 0.05 versus the point-in-time feature")
if c.file("output/bias_pretraining.json", hint="run step 3"):
    b = read_json("output/bias_pretraining.json")
    c.require(abs(b["after"]["CI"]) < 0.02 < abs(b["before"]["CI"]), "oversampling balanced representation (CI ~ 0)")
    c.require(abs(b["after"]["DPL"] - b["before"]["DPL"]) < 0.03, "DPL essentially unchanged by oversampling")
if c.file("output/feature_definitions.json", hint="run step 4"):
    d = read_json("output/feature_definitions.json")
    types = {f["FeatureName"]: f["FeatureType"] for f in d["FeatureDefinitions"]}
    c.require(types.get("customer_id") == "String" and types.get("event_time") == "Fractional"
              and types.get("support_calls") == "Integral", "Feature Store types inferred (String/Fractional/Integral)")
c.finish()
