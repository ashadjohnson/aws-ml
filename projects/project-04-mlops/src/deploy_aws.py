"""Optional AWS step: create the event-driven retraining stack with Terraform (idle cost ~$0) and upsert the
SageMaker Pipeline definition (free). Nothing billable runs until a data file lands - see upload_month_aws.py.

Needs: Terraform >= 1.5, AWS credentials, uv sync --extra sagemaker, MLA_SAGEMAKER_ROLE_ARN.
Optional: MLA_NOTIFY_EMAIL to receive pipeline and approval notifications.
"""
import json
import os
import subprocess
import sys

from aws_ml_course.labkit import aws_guard, require_aws_confirmation, resource_prefix, terraform, write_json


def tf_outputs() -> dict:
    raw = subprocess.run(["terraform", "-chdir=terraform", "output", "-json"], capture_output=True, text=True, check=True).stdout
    return {k: v["value"] for k, v in json.loads(raw).items()}


def main():
    role = os.environ.get("MLA_SAGEMAKER_ROLE_ARN") or sys.exit("Set MLA_SAGEMAKER_ROLE_ARN first.")
    try:
        import sagemaker  # noqa: F401
    except ImportError:
        sys.exit("Install the SageMaker SDK: uv sync --extra sagemaker")
    require_aws_confirmation(
        "P4: Terraform stack (S3, SNS, EventBridge rules, Step Functions, model package group, 2 IAM roles; idle ~$0) "
        "and a SageMaker Pipeline definition (free until executed)",
        [f"{resource_prefix()}-p4-* resources", "an email subscription if MLA_NOTIFY_EMAIL is set"])
    variables = {"region": os.environ.get("AWS_REGION", "us-east-1"), "prefix": resource_prefix(),
                 "notification_email": os.environ.get("MLA_NOTIFY_EMAIL", "")}
    terraform("terraform", "init", "-input=false")
    terraform("terraform", "apply", "-auto-approve", "-input=false", variables=variables)
    outs = tf_outputs()
    write_json("output/aws_resources.json", outs | {"region": variables["region"]})
    from sagemaker_pipeline_aws import upsert

    upsert(role, outs["bucket"], outs["pipeline_name"], outs["model_package_group"])
    print("\nReady. Uploading a month of data starts a billable run: python src/upload_month_aws.py --month 5")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
