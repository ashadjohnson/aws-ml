"""Optional AWS step: a CloudWatch dashboard and alarms for one of YOUR SageMaker endpoints.

  python src/cloudwatch_aws.py --create   # needs MLA_ENDPOINT_NAME (and optional MLA_VARIANT_NAME, default AllTraffic)
  python src/cloudwatch_aws.py --delete

Costs: alarms about $0.10 per alarm-month; a dashboard is free for the first 3 per account, then $3/month.
"""
import argparse
import json
import os
import sys

from aws_ml_course.labkit import aws_client, aws_guard, resource_prefix, write_json


def names():
    p = resource_prefix()
    return f"{p}-endpoint-health", [f"{p}-model-latency-p99", f"{p}-invocation-5xx", f"{p}-page-oncall"]


def dashboard_body(endpoint: str, variant: str, region: str) -> dict:
    dims = ["EndpointName", endpoint, "VariantName", variant]
    def widget(title, metrics, stat="Sum"):
        return {"type": "metric", "width": 12, "height": 6, "properties": {
            "title": title, "region": region, "stat": stat, "period": 300,
            "metrics": [["AWS/SageMaker", m, *dims] for m in metrics]}}
    return {"widgets": [
        widget("Invocations", ["Invocations"]),
        widget("Errors", ["Invocation4XXErrors", "Invocation5XXErrors"]),
        widget("ModelLatency p99 (microseconds)", ["ModelLatency"], "p99"),
        widget("OverheadLatency p99 (microseconds)", ["OverheadLatency"], "p99"),
    ]}


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--create", action="store_true")
    g.add_argument("--delete", action="store_true")
    a = ap.parse_args()
    dash, (lat, err, comp) = names()
    if a.delete:
        cw = aws_client("cloudwatch", "DELETE dashboard and alarms", [dash, lat, err, comp], destructive=True)
        cw.delete_alarms(AlarmNames=[comp])               # composite first: it references the others
        cw.delete_alarms(AlarmNames=[lat, err])
        cw.delete_dashboards(DashboardNames=[dash])
        print(f"deleted {dash}, {lat}, {err}, {comp}")
        return
    endpoint = os.environ.get("MLA_ENDPOINT_NAME") or sys.exit("Set MLA_ENDPOINT_NAME to one of your endpoints first.")
    variant = os.environ.get("MLA_VARIANT_NAME", "AllTraffic")
    region = os.environ.get("AWS_REGION", "us-east-1")
    cw = aws_client("cloudwatch", f"Create dashboard {dash} and 3 alarms for endpoint {endpoint} (about $0.30/month)",
                    [dash, lat, err, comp])
    body = dashboard_body(endpoint, variant, region)
    write_json("output/dashboard.json", body)
    cw.put_dashboard(DashboardName=dash, DashboardBody=json.dumps(body))
    dims = [{"Name": "EndpointName", "Value": endpoint}, {"Name": "VariantName", "Value": variant}]
    cw.put_metric_alarm(AlarmName=lat, Namespace="AWS/SageMaker", MetricName="ModelLatency", Dimensions=dims,
                        ExtendedStatistic="p99", Period=300, EvaluationPeriods=3, DatapointsToAlarm=2,
                        Threshold=500_000, ComparisonOperator="GreaterThanThreshold", TreatMissingData="notBreaching",
                        AlarmDescription="p99 model latency above 500 ms (ModelLatency is in microseconds)")
    cw.put_metric_alarm(AlarmName=err, Namespace="AWS/SageMaker", MetricName="Invocation5XXErrors", Dimensions=dims,
                        Statistic="Sum", Period=300, EvaluationPeriods=3, DatapointsToAlarm=2, Threshold=5,
                        ComparisonOperator="GreaterThanThreshold", TreatMissingData="notBreaching")
    cw.put_composite_alarm(AlarmName=comp, AlarmRule=f"ALARM(\"{lat}\") AND ALARM(\"{err}\")",
                           AlarmDescription="Page only when latency and errors are both bad")
    print(f"created dashboard {dash} and alarms {lat}, {err}, {comp}")
    print(f"https://{region}.console.aws.amazon.com/cloudwatch/home?region={region}#dashboards/dashboard/{dash}")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
