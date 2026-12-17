"""Optional AWS step (billable, about $1-3/month while it exists): KMS key, CloudTrail trail with S3 data events,
CloudTrail -> CloudWatch Logs metric filters and alarms, endpoint alarms and an encrypted SNS topic (Terraform).
Optional: MLA_ALERT_EMAIL to subscribe an address to the alerts."""
import json
import os
import subprocess
import sys

from aws_ml_course.labkit import aws_guard, require_aws_confirmation, resource_prefix, terraform, write_json


def main():
    require_aws_confirmation("P5 security baseline: KMS key (~$1/month), multi-region CloudTrail trail with S3 data events, "
                             "CloudWatch log group, 7 alarms (~$0.70/month), encrypted SNS topic",
                             [f"{resource_prefix()}-p5-* resources", "alias/" + resource_prefix() + "-p5"])
    variables = {"region": os.environ.get("AWS_REGION", "us-east-1"), "prefix": resource_prefix(),
                 "alert_email": os.environ.get("MLA_ALERT_EMAIL", ""), "endpoint_name": f"{resource_prefix()}-p3-fraud"}
    terraform("terraform", "init", "-input=false")
    terraform("terraform", "apply", "-auto-approve", "-input=false", variables=variables)
    raw = subprocess.run(["terraform", "-chdir=terraform", "output", "-json"], capture_output=True, text=True, check=True).stdout
    outs = {k: v["value"] for k, v in json.loads(raw).items()}
    write_json("output/aws_resources.json", outs)
    print(json.dumps(outs, indent=2))
    print("Test it: change something the filters watch (for example update a tag-only bucket policy on the model bucket) "
          "and watch the alarm in CloudWatch within ~10 minutes.")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
