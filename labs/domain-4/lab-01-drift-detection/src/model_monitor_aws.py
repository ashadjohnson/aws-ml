"""Model Monitor for a real endpoint: render the schedule request locally; create/delete it only on request.

  python src/model_monitor_aws.py            # local: write output/monitoring_schedule_request.json
  python src/model_monitor_aws.py --create   # AWS (billable): upload baseline files, create an hourly schedule
  python src/model_monitor_aws.py --delete   # AWS: delete the schedule (asks you to type 'delete')

--create needs: MLA_ENDPOINT_NAME (an endpoint with data capture enabled, e.g. from D3-L01-LAB),
MLA_BUCKET (an S3 bucket you own) and MLA_SAGEMAKER_ROLE_ARN. The analyzer image defaults to us-east-1;
set MLA_MONITOR_IMAGE for other regions (see "Amazon SageMaker Model Monitor prebuilt container" in the docs).
"""
import argparse
import os
import sys

from aws_ml_course.labkit import aws_client, aws_guard, out, resource_prefix, tags_list, write_json

DEFAULT_IMAGE = "156813124566.dkr.ecr.us-east-1.amazonaws.com/sagemaker-model-monitor-analyzer"


def request(endpoint: str, bucket: str, role: str, name: str) -> dict:
    base = f"s3://{bucket}/model-monitor/{name}"
    return {
        "MonitoringScheduleName": name,
        "MonitoringScheduleConfig": {
            "ScheduleConfig": {"ScheduleExpression": "cron(0 * ? * * *)"},          # hourly
            "MonitoringType": "DataQuality",
            "MonitoringJobDefinition": {
                "BaselineConfig": {"ConstraintsResource": {"S3Uri": f"{base}/baseline/constraints.json"},
                                   "StatisticsResource": {"S3Uri": f"{base}/baseline/statistics.json"}},
                "MonitoringInputs": [{"EndpointInput": {"EndpointName": endpoint,
                                                        "LocalPath": "/opt/ml/processing/input/endpoint",
                                                        "S3InputMode": "File", "S3DataDistributionType": "FullyReplicated"}}],
                "MonitoringOutputConfig": {"MonitoringOutputs": [{"S3Output": {
                    "S3Uri": f"{base}/reports", "LocalPath": "/opt/ml/processing/output", "S3UploadMode": "EndOfJob"}}]},
                "MonitoringResources": {"ClusterConfig": {"InstanceCount": 1, "InstanceType": "ml.m5.large", "VolumeSizeInGB": 20}},
                "MonitoringAppSpecification": {"ImageUri": os.environ.get("MLA_MONITOR_IMAGE", DEFAULT_IMAGE)},
                "StoppingCondition": {"MaxRuntimeInSeconds": 3300},
                "Environment": {"publish_cloudwatch_metrics": "Enabled"},
                "RoleArn": role}},
        "Tags": tags_list({"Lab": "D4-L01-LAB"}),
    }


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--create", action="store_true")
    g.add_argument("--delete", action="store_true")
    a = ap.parse_args()
    name = f"{resource_prefix()}-churn-data-quality"
    if a.delete:
        sm = aws_client("sagemaker", f"DELETE monitoring schedule {name}", [name], destructive=True)
        try:
            sm.delete_monitoring_schedule(MonitoringScheduleName=name)
            print(f"deleted {name} (reports already written to S3 are kept)")
        except sm.exceptions.ResourceNotFound:
            print(f"{name} does not exist")
        return
    endpoint = os.environ.get("MLA_ENDPOINT_NAME", "<your-endpoint-with-data-capture>")
    bucket = os.environ.get("MLA_BUCKET", "<your-bucket>")
    role = os.environ.get("MLA_SAGEMAKER_ROLE_ARN", "arn:aws:iam::<account>:role/<sagemaker-role>")
    req = request(endpoint, bucket, role, name)
    write_json(out("monitoring_schedule_request.json"), req)
    print(f"wrote output/monitoring_schedule_request.json for endpoint {endpoint}")
    print("Equivalent SDK: DefaultModelMonitor(...).create_monitoring_schedule(endpoint_input=..., "
          "statistics=..., constraints=..., schedule_cron_expression=CronExpressionGenerator.hourly())")
    if not a.create:
        print("Local only. Add --create (via `aws-ml-course lab run D4-L01-LAB --aws`) to create the schedule.")
        return
    if "<" in endpoint + bucket + role:
        raise SystemExit("Set MLA_ENDPOINT_NAME, MLA_BUCKET and MLA_SAGEMAKER_ROLE_ARN first.")
    s3 = aws_client("s3", f"Upload baseline files to s3://{bucket}/model-monitor/{name}/baseline/",
                    [f"s3://{bucket}/model-monitor/{name}/baseline/"])
    for fname in ("statistics.json", "constraints.json"):
        s3.upload_file(str(out(fname)), bucket, f"model-monitor/{name}/baseline/{fname}")
    sm = aws_client("sagemaker", f"Create HOURLY monitoring schedule {name} on {endpoint} "
                    "(each run is an ml.m5.large processing job, about $0.03 per run)", [name])
    sm.create_monitoring_schedule(**req)
    print(f"created {name}. First report appears after the next full hour. "
          "Stop the cost with: aws-ml-course lab cleanup D4-L01-LAB --aws")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
