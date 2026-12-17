"""Optional AWS step [Advanced, billable]: terraform apply the private ML network.

Interface endpoints bill hourly (about $0.07/hour for 7 endpoints in 1 AZ) until you run the cleanup.
"""
import json
import os
import subprocess
import sys

from aws_ml_course.labkit import aws_guard, require_aws_confirmation, resource_prefix, terraform, write_json


def main():
    region = os.environ.get("AWS_REGION", "us-east-1")
    require_aws_confirmation("terraform apply D4-L07-LAB: private VPC with 7 interface endpoints (~$0.07/hour until destroyed)",
                             ["VPC, private subnet, route table, 2 security groups", "S3 gateway endpoint (free)",
                              "7 interface endpoints (billable hourly)", "KMS key ($1/month, 7-day deletion window)",
                              "S3 bucket with policy", "VPC flow logs + log group + IAM role"])
    terraform("terraform", "init", "-input=false")
    terraform("terraform", "apply", "-auto-approve", "-input=false",
              variables={"region": region, "prefix": resource_prefix()})
    outputs = json.loads(subprocess.run(["terraform", "output", "-json"], cwd="terraform", capture_output=True,
                                        text=True, check=True).stdout)
    info = {k: v["value"] for k, v in outputs.items()} | {"region": region}
    write_json("output/aws_resources.json", info)
    print(json.dumps(info, indent=2))
    print("Use private_subnet_ids, training_security_group_id and kms_key_arn in a training job's VpcConfig, "
          "VolumeKmsKey and OutputDataConfig.KmsKeyId. Destroy with: aws-ml-course lab cleanup D4-L07-LAB --aws")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
