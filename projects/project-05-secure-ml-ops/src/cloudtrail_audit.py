"""CloudTrail audit for the fraud platform: generate a month of CloudTrail records (routine ML activity plus seven
planted incidents) and run detection rules over them, the way a CloudWatch Logs metric filter, an EventBridge rule
or an Athena query over the trail would. Each finding carries the evidence and the first response step."""
import json
import random
from datetime import datetime, timedelta

from aws_ml_course.labkit import out, table, write_json

ACCOUNT = "111122223333"
ROLE = f"arn:aws:sts::{ACCOUNT}:assumed-role/mla-sagemaker-exec/SageMaker"
PIPELINE = f"arn:aws:sts::{ACCOUNT}:assumed-role/mla-pipeline/pipeline"
DATA_SCI = f"arn:aws:sts::{ACCOUNT}:assumed-role/DataScientist/dana"
REVIEWER = f"arn:aws:sts::{ACCOUNT}:assumed-role/RiskReviewer/sam"
OPS = f"arn:aws:sts::{ACCOUNT}:assumed-role/MLPlatformOps/lee"
BUCKET = "mla-academy-models"
START = datetime(2025, 9, 1)


def rec(t, who, source, name, params=None, ip="vpce", error=None, resources=None):
    r = {"eventTime": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "eventSource": f"{source}.amazonaws.com", "eventName": name,
         "userIdentity": {"arn": who, "type": "AssumedRole"}, "requestParameters": params or {},
         "sourceIPAddress": f"{source}.amazonaws.com" if ip == "service" else ("10.0.12.34" if ip == "vpce" else ip),
         "awsRegion": "us-east-1", "readOnly": name.startswith(("Get", "Describe", "List"))}
    if ip == "vpce":
        r["vpcEndpointId"] = "vpce-0a1b2c3d"
    if error:
        r["errorCode"] = error
    if resources:
        r["resources"] = resources
    return r


def generate(seed: int = 3) -> list[dict]:
    rng = random.Random(seed)
    events = []
    for day in range(30):
        base = START + timedelta(days=day)
        for _ in range(rng.randint(20, 40)):                  # routine reads by the serving and pipeline roles
            t = base + timedelta(minutes=rng.randint(0, 1439))
            events.append(rec(t, rng.choice([ROLE, PIPELINE]), "sagemaker", rng.choice(["DescribeEndpoint", "DescribeTrainingJob", "ListModelPackages"])))
            events.append(rec(t, ROLE, "s3", "GetObject", {"bucketName": BUCKET, "key": "models/v2/model.tar.gz"}))
        if day % 7 == 1:                                      # weekly retraining by the pipeline role
            t = base + timedelta(hours=3)
            events += [rec(t, PIPELINE, "sagemaker", "CreateTrainingJob", {"trainingJobName": f"p4-train-{day}",
                                                                          "enableNetworkIsolation": True}, ip="service"),
                       rec(t + timedelta(minutes=40), PIPELINE, "sagemaker", "CreateModelPackage", {"modelPackageGroupName": "mla-fraud-detector"}, ip="service")]
            events.append(rec(t + timedelta(hours=7), REVIEWER, "sagemaker", "UpdateModelPackage", {"modelApprovalStatus": "Approved",
                              "modelPackageArn": f"arn:aws:sagemaker:us-east-1:{ACCOUNT}:model-package/mla-fraud-detector/{day}"}))
        if day in (8, 22):                                    # planned deployments in the Tuesday change window
            events.append(rec(base + timedelta(hours=14), OPS, "sagemaker", "UpdateEndpoint",
                              {"endpointName": "mla-academy-p3-fraud", "endpointConfigName": f"fraud-cfg-{day}", "dataCapture": True}))
    # ---- planted incidents
    events += [
        rec(START + timedelta(days=12, hours=2, minutes=13), DATA_SCI, "sagemaker", "UpdateEndpoint",
            {"endpointName": "mla-academy-p3-fraud", "endpointConfigName": "fraud-cfg-quickfix", "dataCapture": False}, ip="203.0.113.50"),
        rec(START + timedelta(days=12, hours=2, minutes=20), DATA_SCI, "cloudtrail", "StopLogging",
            {"name": "mla-academy-trail"}, ip="203.0.113.50", error="AccessDenied"),
        rec(START + timedelta(days=15, hours=11), OPS, "kms", "ScheduleKeyDeletion",
            {"keyId": "alias/mla-academy-p5", "pendingWindowInDays": 7}),
        rec(START + timedelta(days=17, hours=16), DATA_SCI, "s3", "PutBucketPolicy",
            {"bucketName": BUCKET, "policy": {"Statement": [{"Effect": "Allow", "Principal": "*", "Action": "s3:GetObject"}]}}),
        rec(START + timedelta(days=19, hours=4, minutes=2), ROLE, "s3", "GetObject",
            {"bucketName": BUCKET, "key": "models/v2/model.tar.gz"}, ip="198.51.100.77"),
        rec(START + timedelta(days=25, hours=9), DATA_SCI, "sagemaker", "UpdateModelPackage",
            {"modelApprovalStatus": "Approved", "modelPackageArn": f"arn:aws:sagemaker:us-east-1:{ACCOUNT}:model-package/mla-fraud-detector/99"}),
    ]
    for i in range(25):                                       # reconnaissance: a burst of denied calls
        events.append(rec(START + timedelta(days=27, hours=1, seconds=7 * i), f"arn:aws:sts::{ACCOUNT}:assumed-role/ci-runner/build",
                          rng.choice(["iam", "kms", "sagemaker", "s3"]), rng.choice(["ListRoles", "ListKeys", "ListEndpoints", "ListBuckets", "GetBucketPolicy"]),
                          ip="192.0.2.10", error="AccessDenied"))
    events.sort(key=lambda e: e["eventTime"])
    return events


def in_change_window(t: str) -> bool:
    dt = datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ")
    return dt.weekday() == 1 and 13 <= dt.hour < 17          # Tuesdays 13:00-17:00 UTC


def detect(events: list[dict]) -> list[dict]:
    findings = []

    def add(sev, rule, e, evidence, response):
        findings.append({"severity": sev, "rule": rule, "time": e["eventTime"], "principal": e["userIdentity"]["arn"].split("/")[-2],
                         "evidence": evidence, "response": response})

    for e in events:
        n, p = e["eventName"], e["requestParameters"]
        if n in ("StopLogging", "DeleteTrail", "UpdateTrail"):
            add("CRITICAL", "audit trail tampering", e, f"{n} on {p.get('name')} ({e.get('errorCode', 'succeeded')})",
                "revoke the session; SCP-deny cloudtrail:StopLogging/DeleteTrail; review everything this principal did")
        if n == "ScheduleKeyDeletion":
            add("CRITICAL", "KMS key scheduled for deletion", e, f"{p['keyId']} in {p['pendingWindowInDays']} days: every artefact and capture encrypted with it becomes unreadable",
                "CancelKeyDeletion now; require a change ticket and two-person approval for key deletion")
        if n == "UpdateEndpoint" and (not p.get("dataCapture") or not in_change_window(e["eventTime"])):
            add("HIGH", "endpoint change outside process", e,
                f"{p['endpointConfigName']}: data capture {'OFF' if not p.get('dataCapture') else 'on'}, "
                f"{'outside' if not in_change_window(e['eventTime']) else 'inside'} the change window, from {e['sourceIPAddress']}",
                "roll back to the last approved endpoint config; deploy only through the release pipeline role")
        if n == "PutBucketPolicy" and '"Principal": "*"' in json.dumps(p.get("policy", {})):
            add("CRITICAL", "model bucket made public", e, f"{p['bucketName']} policy grants s3:GetObject to Principal *",
                "restore the policy; account-level Block Public Access; check S3 data events for reads since then")
        if e["eventSource"] == "s3.amazonaws.com" and n == "GetObject" and "vpcEndpointId" not in e and "mla-sagemaker-exec" in e["userIdentity"]["arn"]:
            add("HIGH", "execution-role credentials used outside the VPC", e, f"{p['key']} read from {e['sourceIPAddress']} without a VPC endpoint",
                "possible credential theft: revoke active sessions for the role; add aws:SourceVpce to the bucket policy")
        if n == "UpdateModelPackage" and p.get("modelApprovalStatus") == "Approved" and "RiskReviewer" not in e["userIdentity"]["arn"]:
            add("HIGH", "model approved by a non-reviewer", e, f"{p['modelPackageArn'].split('/')[-1]} approved by {e['userIdentity']['arn'].split('/')[-2]}",
                "set the version back to PendingManualApproval; restrict UpdateModelPackage approval to the reviewer role")
    denied = {}
    for e in events:
        if e.get("errorCode") == "AccessDenied":
            key = (e["userIdentity"]["arn"], e["eventTime"][:13])
            denied.setdefault(key, []).append(e)
    for (who, hour), evs in denied.items():
        if len(evs) >= 10:
            add("MEDIUM", "access-denied burst (reconnaissance?)", evs[0], f"{len(evs)} denied calls in one hour across "
                f"{len({x['eventSource'] for x in evs})} services from {evs[0]['sourceIPAddress']}",
                "check whether the CI runner was compromised or misconfigured; rotate its credentials")
    order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2}
    return sorted(findings, key=lambda f: (order[f["severity"]], f["time"]))


def main():
    events = generate()
    findings = detect(events)
    print(f"{len(events):,} CloudTrail records over 30 days; {len(findings)} findings\n")
    table(findings, ["severity", "rule", "time", "principal", "evidence"])
    print("\nfirst response for each finding is in output/cloudtrail_findings.json")
    print("In AWS: the same logic runs as CloudWatch Logs metric filters + alarms on the trail (terraform/main.tf),\n"
          "EventBridge rules on CloudTrail events, or Athena queries over the trail bucket for investigations.")
    write_json(out("cloudtrail_events.json"), events)
    write_json(out("cloudtrail_findings.json"), findings)


if __name__ == "__main__":
    main()
