"""Optional AWS step (billable, about $0.05 per run): upload one month of raw data to data/monthly/. EventBridge
matches the Object Created event, Step Functions starts the SageMaker Pipeline, and you get an SNS notification
when it finishes. Then approve or reject the new model package in SageMaker Studio or with the CLI:
  aws sagemaker update-model-package --model-package-arn <arn> --model-approval-status Approved
"""
import argparse
import sys
import time

from features import make_month

from aws_ml_course.labkit import aws_guard, out, read_json, require_aws_confirmation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", type=int, default=5)
    ap.add_argument("--inject", choices=["none", "drift", "label_bug"], default="none")
    a = ap.parse_args()
    if not out("aws_resources.json").exists():
        sys.exit("Deploy the stack first: python src/deploy_aws.py")
    res = read_json(out("aws_resources.json"))
    key = f"data/monthly/2025-{a.month:02d}/transactions.csv"
    require_aws_confirmation(f"Upload month {a.month} to s3://{res['bucket']}/{key}: this STARTS the retraining pipeline "
                             "(2 Processing jobs + 1 Training job on ml.m5.large, ~15 minutes, about $0.05)",
                             [f"s3://{res['bucket']}/{key}", "Step Functions execution", "SageMaker Pipeline execution"])
    import boto3

    path = out(f"month-{a.month}.csv")
    make_month(a.month, a.inject).to_csv(path, index=False)
    boto3.client("s3").upload_file(str(path), res["bucket"], key)
    print(f"uploaded {key}. Watching the state machine for up to 2 minutes ...")
    sfn = boto3.client("stepfunctions")
    for _ in range(12):
        runs = sfn.list_executions(stateMachineArn=res["state_machine_arn"], maxResults=1)["executions"]
        if runs:
            print(f"Step Functions execution {runs[0]['name']}: {runs[0]['status']}")
            break
        time.sleep(10)
    print("Follow it in the Step Functions and SageMaker Pipelines consoles; the SNS topic reports the result.")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
