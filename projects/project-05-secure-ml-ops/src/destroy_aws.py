"""Delete everything the P5 AWS steps created (asks you to type 'delete'). The KMS key is scheduled for deletion
after 7 days (the minimum AWS allows); data encrypted with it becomes unreadable then."""
import os
import sys
from pathlib import Path

from aws_ml_course.labkit import aws_guard, out, require_aws_confirmation, resource_prefix, terraform


def main():
    if Path(out("aws_monitor.json")).exists():
        print("A Model Monitor schedule is recorded: delete it first with python src/model_monitor_aws.py --delete")
    if not Path("terraform/terraform.tfstate").exists():
        print("No Terraform state - nothing to destroy.")
        return
    require_aws_confirmation("terraform destroy P5", ["CloudTrail trail and its log bucket (all logs)", "model bucket and objects",
                             "log group, metric filters, alarms, SNS topic", "KMS key (scheduled for deletion in 7 days)"], destructive=True)
    terraform("terraform", "destroy", "-auto-approve", "-input=false",
              variables={"region": os.environ.get("AWS_REGION", "us-east-1"), "prefix": resource_prefix()})
    Path(out("aws_resources.json")).unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(aws_guard(main))
