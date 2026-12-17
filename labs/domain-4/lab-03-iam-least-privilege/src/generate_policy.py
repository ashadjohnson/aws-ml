"""Generate a least-privilege policy from (simulated) CloudTrail activity, like IAM Access Analyzer
policy generation, and compare it with the broad policy the role has today.

1. Simulates 30 days of CloudTrail events for the training role (output/cloudtrail.jsonl).
2. Groups the events by action and collapses object ARNs to their prefix (bucket/curated/churn/*).
3. Adds the conditions generation cannot infer (iam:PassedToService) and writes output/generated_policy.json.
"""
import json
import random
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from policy_lint import lint
from aws_ml_course.labkit import out, table, write_json

ACCOUNT, REGION = "111122223333", "us-east-1"
KEY = f"arn:aws:kms:{REGION}:{ACCOUNT}:key/1234abcd-12ab-34cd-56ef-1234567890ab"
ROLE = f"arn:aws:sts::{ACCOUNT}:assumed-role/mla-sagemaker-training/SageMaker"


def simulate(days: int = 30) -> list[dict]:
    rng = random.Random(5)
    events, t0 = [], datetime(2026, 11, 1, tzinfo=timezone.utc)
    def ev(t, source, name, resources, **extra):
        events.append({"eventTime": t.isoformat(), "eventSource": source, "eventName": name,
                       "userIdentity": {"type": "AssumedRole", "arn": ROLE},
                       "resources": [{"ARN": r} for r in resources], **extra})
    for d in range(days):
        if rng.random() < 0.6:                       # a training run on ~60% of days
            t = t0 + timedelta(days=d, hours=rng.randint(0, 23))
            for part in range(rng.randint(3, 8)):
                ev(t, "s3.amazonaws.com", "GetObject", [f"arn:aws:s3:::mla-data-{ACCOUNT}/curated/churn/date={d:02d}/part-{part}.parquet"])
                ev(t, "kms.amazonaws.com", "Decrypt", [KEY])
            ev(t, "s3.amazonaws.com", "ListBucket", [f"arn:aws:s3:::mla-data-{ACCOUNT}"], requestParameters={"prefix": "curated/churn/"})
            ev(t, "s3.amazonaws.com", "PutObject", [f"arn:aws:s3:::mla-models-{ACCOUNT}/churn/run-{d:02d}/output/model.tar.gz"])
            ev(t, "kms.amazonaws.com", "GenerateDataKey", [KEY])
            ev(t, "logs.amazonaws.com", "CreateLogStream", [f"arn:aws:logs:{REGION}:{ACCOUNT}:log-group:/aws/sagemaker/TrainingJobs:log-stream:run-{d}"])
            ev(t, "logs.amazonaws.com", "PutLogEvents", [f"arn:aws:logs:{REGION}:{ACCOUNT}:log-group:/aws/sagemaker/TrainingJobs:log-stream:run-{d}"])
            ev(t, "monitoring.amazonaws.com", "PutMetricData", [], requestParameters={"namespace": "/aws/sagemaker/TrainingJobs"})
    return events


SERVICE_PREFIX = {"s3.amazonaws.com": "s3", "kms.amazonaws.com": "kms", "logs.amazonaws.com": "logs",
                  "monitoring.amazonaws.com": "cloudwatch"}


def collapse(arns: set[str]) -> list[str]:
    """Collapse object/stream ARNs to the shortest common 'directory' + '*'."""
    if len(arns) == 1:
        return sorted(arns)
    parts = [a.split("/") for a in arns]
    common = []
    for segs in zip(*parts):
        if len(set(segs)) != 1:
            break
        common.append(segs[0])
    if ":log-stream:" in next(iter(arns)):                       # logs: group ARN + ":*"
        return [next(iter(arns)).split(":log-stream:")[0] + ":*"]
    return ["/".join(common) + "/*"] if common and len(common) < len(parts[0]) else sorted(arns)


def generate(events: list[dict]) -> tuple[dict, dict]:
    used: dict[str, set] = defaultdict(set)
    for e in events:
        action = f"{SERVICE_PREFIX[e['eventSource']]}:{e['eventName']}"
        used[action] |= {r["ARN"] for r in e["resources"]} or {"*"}
    by_resource: dict[tuple, list] = defaultdict(list)
    for action, arns in used.items():
        by_resource[tuple(collapse(arns))].append(action)
    statements = []
    for i, (resources, actions) in enumerate(sorted(by_resource.items())):
        st = {"Sid": f"Generated{i}", "Effect": "Allow", "Action": sorted(actions), "Resource": list(resources)}
        if resources == ("*",) and actions == ["cloudwatch:PutMetricData"]:
            st["Condition"] = {"StringEquals": {"cloudwatch:namespace": "/aws/sagemaker/TrainingJobs"}}
        statements.append(st)
    statements.append({"Sid": "PassOnlyToSageMaker", "Effect": "Allow", "Action": "iam:PassRole",
                       "Resource": f"arn:aws:iam::{ACCOUNT}:role/mla-sagemaker-training",
                       "Condition": {"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}}})
    return {"Version": "2012-10-17", "Statement": statements}, used


def main():
    events = simulate()
    with open(out("cloudtrail.jsonl"), "w") as fh:
        fh.writelines(json.dumps(e) + "\n" for e in events)
    policy, used = generate(events)
    write_json("output/generated_policy.json", policy)
    print(json.dumps(policy, indent=2))
    findings = lint(policy)
    print(f"\nlint findings on the generated policy: {len(findings)}")
    for f in findings:
        print(f"  {f['severity']} [{f['sid']}] {f['finding']}")
    # How much did the broad policy over-grant? sagemaker:* + s3:* is hundreds of actions; the role used:
    rows = [{"service": svc, "actions used": ", ".join(sorted(a.split(":")[1] for a in used if a.startswith(svc + ":")))}
            for svc in sorted({a.split(":")[0] for a in used})]
    print(f"\n{len(events)} CloudTrail events over 30 days, {len(used)} distinct actions used:")
    table(rows, ["service", "actions used"])
    write_json("output/generation_summary.json", {"events": len(events), "actions_used": sorted(used),
                                                  "lint_findings": findings})
    print("\nGeneration cannot see conditions (iam:PassedToService, encryption headers) or rare actions "
          "(quarterly jobs): review before replacing the broad policy.")


if __name__ == "__main__":
    main()
