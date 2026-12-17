"""Optional AWS step [Advanced]: terraform apply the S3 -> EventBridge -> Step Functions module.

Creates: S3 bucket, SNS topic, Lambda function, 4 IAM roles, a Standard state machine, an EventBridge rule.
None of these cost money while idle.
"""
import json
import os
import subprocess
import sys

from aws_ml_course.labkit import aws_guard, require_aws_confirmation, resource_prefix, terraform, write_json


def main():
    region = os.environ.get("AWS_REGION", "us-east-1")
    require_aws_confirmation("terraform apply D3-L07-LAB (idle resources are free)",
                             ["S3 bucket", "SNS topic", "Lambda function", "Step Functions state machine",
                              "EventBridge rule + target", "4 IAM roles"])
    terraform("terraform", "init", "-input=false")
    terraform("terraform", "apply", "-auto-approve", "-input=false",
              variables={"region": region, "prefix": resource_prefix()})
    outputs = json.loads(subprocess.run(["terraform", "output", "-json"], cwd="terraform", capture_output=True,
                                        text=True, check=True).stdout)
    info = {k: v["value"] for k, v in outputs.items()} | {"region": region}
    write_json("output/aws_resources.json", info)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    sys.exit(aws_guard(main))
