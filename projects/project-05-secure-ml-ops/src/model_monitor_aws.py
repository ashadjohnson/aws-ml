"""Optional AWS step (billable): SageMaker Model Monitor on Capstone 3's endpoint with the SageMaker SDK.

  python src/model_monitor_aws.py --create   # baseline job (~$0.02) + HOURLY data quality schedule (~$0.03 per run)
  python src/model_monitor_aws.py --delete   # delete the schedule (asks you to type 'delete')

Needs the P3 endpoint running with data capture (python src/deploy_aws.py --allow-pending --keep in Capstone 3),
uv sync --extra sagemaker, MLA_SAGEMAKER_ROLE_ARN and MLA_BUCKET. Captured requests are headerless CSV rows of the
10 features, so the baseline is computed from P2's training features in the same headerless layout.
"""
import argparse
import os
import sys

import pandas as pd

from aws_ml_course.labkit import aws_client, aws_guard, out, require_aws_confirmation, resource_prefix, tags_list, write_json

ENDPOINT = f"{resource_prefix()}-p3-fraud"
SCHEDULE = f"{resource_prefix()}-p5-data-quality"
P2_TRAIN = "../project-02-model-development/output/data/train.csv"


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--create", action="store_true")
    g.add_argument("--delete", action="store_true")
    a = ap.parse_args()
    if a.delete:
        sm = aws_client("sagemaker", f"DELETE monitoring schedule {SCHEDULE}", [SCHEDULE], destructive=True)
        try:
            sm.delete_monitoring_schedule(MonitoringScheduleName=SCHEDULE)
            print(f"deleted {SCHEDULE}; reports already in S3 are kept")
        except sm.exceptions.ResourceNotFound:
            print(f"{SCHEDULE} does not exist")
        return
    role = os.environ.get("MLA_SAGEMAKER_ROLE_ARN") or sys.exit("Set MLA_SAGEMAKER_ROLE_ARN first.")
    bucket = os.environ.get("MLA_BUCKET") or sys.exit("Set MLA_BUCKET to an S3 bucket you own.")
    try:
        from sagemaker.model_monitor import CronExpressionGenerator, DefaultModelMonitor
        from sagemaker.model_monitor.dataset_format import DatasetFormat
    except ImportError:
        sys.exit("Install the SageMaker SDK: uv sync --extra sagemaker")
    import boto3

    try:
        ep = boto3.client("sagemaker").describe_endpoint(EndpointName=ENDPOINT)
    except Exception:
        sys.exit(f"Endpoint {ENDPOINT} not found. Run Capstone 3's deploy_aws.py with --keep first.")
    if not ep.get("DataCaptureConfig", {}).get("EnableCapture"):
        sys.exit(f"{ENDPOINT} has no data capture: Model Monitor would have nothing to analyse.")
    require_aws_confirmation(f"Model Monitor on {ENDPOINT}: 1 baselining job (~$0.02) and an HOURLY data quality schedule "
                             "(~$0.03 per run, ~$22/month until you delete it)", [SCHEDULE, f"s3://{bucket}/p5/monitor/"])
    features = pd.read_csv(P2_TRAIN, header=None).iloc[:, 1:]          # drop the label: capture has features only
    features.to_csv(out("baseline_features.csv"), header=False, index=False)
    monitor = DefaultModelMonitor(role=role, instance_count=1, instance_type="ml.m5.large", volume_size_in_gb=20,
                                  max_runtime_in_seconds=3300, tags=tags_list({"Capstone": "P5"}))
    monitor.suggest_baseline(baseline_dataset=str(out("baseline_features.csv")), dataset_format=DatasetFormat.csv(header=False),
                             output_s3_uri=f"s3://{bucket}/p5/monitor/baseline", wait=True, logs=False)
    monitor.create_monitoring_schedule(monitor_schedule_name=SCHEDULE, endpoint_input=ENDPOINT,
                                       output_s3_uri=f"s3://{bucket}/p5/monitor/reports",
                                       statistics=monitor.baseline_statistics(), constraints=monitor.suggested_constraints(),
                                       schedule_cron_expression=CronExpressionGenerator.hourly(), enable_cloudwatch_metrics=True)
    write_json(out("aws_monitor.json"), {"schedule": SCHEDULE, "endpoint": ENDPOINT, "reports": f"s3://{bucket}/p5/monitor/reports"})
    print(f"created {SCHEDULE}. The first report lands after the next full hour; violations appear as CloudWatch metrics "
          "in /aws/sagemaker/Endpoints/data-metrics. Delete it with: python src/model_monitor_aws.py --delete")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
