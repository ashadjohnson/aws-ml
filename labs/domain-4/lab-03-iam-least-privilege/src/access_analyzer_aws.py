"""Optional AWS step: validate policies with IAM Access Analyzer (read-only, creates nothing, free).

Runs ValidatePolicy on the generated policy and on the broad policy and prints the findings.
"""
import json
import sys
from pathlib import Path

from aws_ml_course.labkit import aws_client, aws_guard, write_json


def main():
    aa = aws_client("accessanalyzer", "Validate 3 policies with IAM Access Analyzer (read-only)",
                    ["no resources are created"])
    targets = [("output/generated_policy.json", "IDENTITY_POLICY"),
               ("policies/broad-execution-role.json", "IDENTITY_POLICY"),
               ("policies/bucket-policy-public.json", "RESOURCE_POLICY")]
    report = {}
    for path, kind in targets:
        kwargs = {"policyDocument": Path(path).read_text(), "policyType": kind}
        if kind == "RESOURCE_POLICY":
            kwargs["validatePolicyResourceType"] = "AWS::S3::Bucket"
        findings = aa.validate_policy(**kwargs)["findings"]
        report[path] = [{"type": f["findingType"], "issue": f["issueCode"], "detail": f["findingDetails"]} for f in findings]
        print(f"\n{path}: {len(findings)} finding(s)")
        for f in findings:
            print(f"  {f['findingType']:<16} {f['issueCode']}: {f['findingDetails'][:110]}")
    write_json("output/access_analyzer.json", report)
    print("\nCompare with output/lint_report.json: which issues did each tool catch?")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
