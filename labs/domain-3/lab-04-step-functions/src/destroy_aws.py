"""Destroy everything the Terraform module created (asks you to type 'delete')."""
import os
import sys
from pathlib import Path

from aws_ml_course.labkit import aws_guard, require_aws_confirmation, resource_prefix, terraform


def main():
    if not Path("terraform/terraform.tfstate").exists():
        print("No Terraform state found - nothing to destroy.")
        return
    require_aws_confirmation("terraform destroy D3-L07-LAB resources",
                             ["S3 bucket (and objects)", "SNS topic", "Lambda function", "state machine",
                              "EventBridge rule", "4 IAM roles"], destructive=True)
    terraform("terraform", "destroy", "-auto-approve", "-input=false",
              variables={"region": os.environ.get("AWS_REGION", "us-east-1"), "prefix": resource_prefix()})
    Path("output/aws_resources.json").unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(aws_guard(main))
