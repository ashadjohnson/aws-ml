"""Lint IAM identity and resource policies for the least-privilege mistakes the exam (and auditors) look for.

Each finding has a severity: ERROR (fix before use), WARNING (justify or fix), INFO.
AWS-side equivalent: IAM Access Analyzer policy validation (see src/access_analyzer_aws.py).
"""
import json
import sys
from pathlib import Path

from aws_ml_course.labkit import table, write_json

WRITE_HINTS = ("Put", "Create", "Delete", "Update", "Attach", "Pass", "Start", "Stop", "Invoke", "*")
CONSTRAINING_KEYS = ("aws:sourcevpce", "aws:principalorgid", "aws:sourcearn", "aws:sourceaccount", "aws:principalarn")


def as_list(v):
    return v if isinstance(v, list) else [v] if v is not None else []


def lint(policy: dict) -> list[dict]:
    found = []
    def add(sev, sid, msg):
        found.append({"severity": sev, "sid": sid, "finding": msg})
    for i, st in enumerate(as_list(policy.get("Statement"))):
        sid = st.get("Sid", f"#{i}")
        if st.get("Effect") != "Allow":
            continue
        actions = as_list(st.get("Action"))
        resources = as_list(st.get("Resource"))
        cond = st.get("Condition", {})
        cond_keys = {k.lower() for block in cond.values() for k in block}
        if "NotAction" in st:
            add("ERROR", sid, "Allow with NotAction grants every action except the listed ones (including future actions)")
        for a in actions:
            if a == "*" or a.endswith(":*"):
                add("ERROR", sid, f"wildcard action '{a}'")
        if "*" in resources and any(any(h in a.split(":")[-1] for h in WRITE_HINTS) for a in actions) and not cond:
            add("ERROR", sid, "write/administrative actions on Resource '*' with no condition")
        elif "*" in resources and not cond:
            add("WARNING", sid, "Resource '*' (acceptable only for actions without resource-level permissions)")
        if any(a.lower() == "iam:passrole" for a in actions):
            if "*" in resources:
                add("ERROR", sid, "iam:PassRole on '*' lets the caller hand any role (including admin roles) to a service")
            if "iam:passedtoservice" not in cond_keys:
                add("WARNING", sid, "iam:PassRole without an iam:PassedToService condition")
        if any(a.lower().startswith("kms:") for a in actions) and "*" in resources:
            add("WARNING", sid, "KMS actions on every key; scope to the key ARNs the workload uses")
        principal = st.get("Principal")
        if principal == "*" or (isinstance(principal, dict) and "*" in as_list(principal.get("AWS"))):
            if not cond_keys & set(CONSTRAINING_KEYS):
                add("ERROR", sid, "Principal '*' without aws:SourceVpce / aws:PrincipalOrgID / aws:SourceArn condition: public access")
    is_resource_policy = any("Principal" in st for st in as_list(policy.get("Statement")))
    if is_resource_policy:
        tls = any(st.get("Effect") == "Deny" and "aws:securetransport" in
                  {k.lower() for b in st.get("Condition", {}).values() for k in b} for st in as_list(policy.get("Statement")))
        if not tls:
            add("INFO", "-", "bucket policy has no Deny for aws:SecureTransport = false (TLS not enforced)")
    return found


def main(paths: list[str]):
    report, rows = {}, []
    for p in paths:
        findings = lint(json.loads(Path(p).read_text()))
        report[Path(p).stem] = findings
        counts = {s: sum(f["severity"] == s for f in findings) for s in ("ERROR", "WARNING", "INFO")}
        rows.append({"policy": Path(p).stem, **counts})
        print(f"\n{p}")
        for f in findings:
            print(f"  {f['severity']:<7} [{f['sid']}] {f['finding']}")
        if not findings:
            print("  no findings")
    print()
    table(rows, ["policy", "ERROR", "WARNING", "INFO"])
    write_json("output/lint_report.json", report)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or sorted(str(p) for p in Path("policies").glob("*.json"))))
