"""Delete everything the P4 AWS steps created (asks you to type 'delete'): the SageMaker Pipeline, every model
package in the group (a group cannot be deleted while it has versions), then the Terraform stack."""
import os
import sys
from pathlib import Path

from aws_ml_course.labkit import aws_guard, out, read_json, require_aws_confirmation, resource_prefix, terraform


def main():
    if not Path(out("aws_resources.json")).exists() and not Path("terraform/terraform.tfstate").exists():
        print("Nothing recorded to destroy.")
        return
    res = read_json(out("aws_resources.json")) if Path(out("aws_resources.json")).exists() else {}
    require_aws_confirmation("Destroy P4", [f"SageMaker Pipeline {res.get('pipeline_name', '?')} and its execution history",
                             f"all model packages in {res.get('model_package_group', '?')}",
                             "S3 bucket (with all data and model artefacts), SNS topic, EventBridge rules, state machine, IAM roles"],
                             destructive=True)
    import boto3

    sm = boto3.client("sagemaker")
    if res.get("pipeline_name"):
        try:
            sm.delete_pipeline(PipelineName=res["pipeline_name"])
            print(f"deleted pipeline {res['pipeline_name']}")
        except sm.exceptions.ResourceNotFound:
            pass
    if res.get("model_package_group"):
        for page in sm.get_paginator("list_model_packages").paginate(ModelPackageGroupName=res["model_package_group"]):
            for pkg in page["ModelPackageSummaryList"]:
                sm.delete_model_package(ModelPackageName=pkg["ModelPackageArn"])
                print(f"deleted {pkg['ModelPackageArn']}")
    if Path("terraform/terraform.tfstate").exists():
        terraform("terraform", "destroy", "-auto-approve", "-input=false",
                  variables={"region": os.environ.get("AWS_REGION", "us-east-1"), "prefix": resource_prefix()})
    Path(out("aws_resources.json")).unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(aws_guard(main))
