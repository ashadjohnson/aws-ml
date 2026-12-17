"""Validate capstone P5 outputs."""
import json
from pathlib import Path

from aws_ml_course.labkit import Checks

c = Checks("P5")
o = Path("output")


def load(name):
    return json.loads((o / name).read_text())


if c.file(o / "posture.json", "posture check ran", hint="run step 1"):
    p = load("posture.json")
    c.require(p["account-insecure"]["failing"]["HIGH"] >= 5, "insecure account: high-severity findings detected")
    c.require(all(x["status"] == "PASS" for x in p["account-secure"]["controls"]), "remediated account passes every control")
    c.require(len({x["service"] for x in p["account-secure"]["controls"]}) >= 7, "controls span IAM, KMS, VPC, S3, CloudTrail, CloudWatch, Model Monitor")
if c.file(o / "cloudtrail_findings.json", "CloudTrail audit ran", hint="run step 2"):
    f = load("cloudtrail_findings.json")
    rules = {x["rule"] for x in f}
    c.require(len(f) == 7 and len(rules) == 7, "all 7 planted incidents found, no false positives")
    c.require(all(x["response"] for x in f), "every finding has a first response")
if c.file(o / "operations.json", "12-month operations simulation ran", hint="run step 3"):
    ops = load("operations.json")
    pol = {p["policy"]: p for p in ops["policies"]}
    c.require(pol["never"]["total_cost"] > max(pol["monthly"]["total_cost"], pol["triggered"]["total_cost"]),
              "never retraining is the most expensive policy")
    trig = pol["triggered"]["timeline"]
    c.require(any("drift" in t["alarms"] for t in trig) and any("quality" in t["alarms"] for t in trig),
              "drift and model-quality alarms both fired")
    first_drift = min(t["month"] for t in trig if "drift" in t["alarms"])
    first_quality = min(t["month"] for t in trig if "quality" in t["alarms"])
    c.require(first_drift < first_quality, "the drift alarm warns before the (label-delayed) quality alarm")
    c.require(len({s["cheapest"] for s in ops["sensitivity"]}) >= 2, "sensitivity shows the cheapest policy depends on retrain cost")
if c.file(o / "guardrails.json", "guardrail evaluation ran", hint="run step 4"):
    g = load("guardrails.json")
    cases = {x["id"]: x for x in g["cases"]}
    c.require(not any(x["action"] == "BLOCK" and x["expected"] != "BLOCK" for x in g["cases"]), "no false blocks")
    c.require(cases["card-in-question"]["action"] == "ANONYMIZE" and "{CREDIT_DEBIT_CARD_NUMBER}" in cases["card-in-question"]["output"],
              "card numbers anonymised")
    c.require(cases["hallucinated-answer"]["action"] == "BLOCK" and cases["grounded-answer"]["action"] == "NONE",
              "contextual grounding blocks the unsupported answer only")
    req = g["request"]
    c.require({"topicPolicyConfig", "contentPolicyConfig", "sensitiveInformationPolicyConfig", "contextualGroundingPolicyConfig"} <= set(req),
              "CreateGuardrail request covers topics, content, PII and grounding")
if c.file(o / "token_spend.json", "token spend report ran", hint="run step 5"):
    t = load("token_spend.json")
    c.require(any(a["day"] == 21 for a in t["anomalies"]), "the day-21 retry-loop spike was detected")
    c.require(sum(s["monthly_saving"] for s in t["savings"]) > 0.5 * t["total_cost"], "savings plan covers more than half the spend")
if c.file(o / "ops_report.md", "operations and security review written", hint="run step 6"):
    text = (o / "ops_report.md").read_text()
    c.require(all(h in text for h in ("## 1. Posture", "## 2. CloudTrail", "## 3. Model operations", "## 4. GenAI", "## 6. Decisions")),
              "review has posture, CloudTrail, operations, GenAI and decision sections")
c.finish()
