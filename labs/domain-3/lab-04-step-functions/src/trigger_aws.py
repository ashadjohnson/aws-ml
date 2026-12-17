"""Optional AWS step: upload a 10-row CSV to raw/ and watch EventBridge start the workflow.

The file is too small (< 1000 rows), so the Choice state routes to NotifyFailure -> Failed and no
training job (the billable part) is started. Prints the execution history.
"""
import io
import json
import sys
import time
from pathlib import Path

from aws_ml_course.datasets import make_churn
from aws_ml_course.labkit import aws_client, aws_guard


def main():
    info_path = Path("output/aws_resources.json")
    if not info_path.exists():
        raise SystemExit("Run the deploy step first (output/aws_resources.json not found).")
    info = json.loads(info_path.read_text())
    key = f"raw/tiny-{int(time.time())}.csv"
    s3 = aws_client("s3", f"Upload a 10-row CSV to s3://{info['bucket']}/{key}", [f"s3://{info['bucket']}/{key}"])
    buf = io.StringIO()
    make_churn(10, seed=1).to_csv(buf, index=False)
    s3.put_object(Bucket=info["bucket"], Key=key, Body=buf.getvalue().encode())
    print(f"uploaded {key}; waiting for EventBridge to start an execution...")
    sfn = aws_client("stepfunctions", "Read Step Functions executions", [info["state_machine_arn"]])
    execution = None
    for _ in range(24):                                   # up to 2 minutes
        time.sleep(5)
        if execution is None:
            for e in sfn.list_executions(stateMachineArn=info["state_machine_arn"], maxResults=10)["executions"]:
                detail = sfn.describe_execution(executionArn=e["executionArn"])
                if json.loads(detail["input"]).get("key") == key:
                    execution = detail
                    break
        else:
            execution = sfn.describe_execution(executionArn=execution["executionArn"])
        if execution and execution["status"] != "RUNNING":
            break
    if not execution:
        raise SystemExit("No execution started within 2 minutes. Check that the bucket has EventBridge notifications "
                         "enabled and the rule pattern matches (aws events test-event-pattern).")
    print(f"execution {execution['name']}: {execution['status']}")
    history = sfn.get_execution_history(executionArn=execution["executionArn"], maxResults=50)["events"]
    for ev in history:
        name = next((v.get("name") for k, v in ev.items() if k.endswith("EventDetails") and isinstance(v, dict) and v.get("name")), "")
        print(f"  {ev['id']:>3} {ev['type']:<32} {name}")
    out = {"execution": execution["name"], "status": execution["status"], "key": key}
    Path("output/aws_execution.json").write_text(json.dumps(out, indent=2))
    print("Expected: FAILED via IsValid -> NotifyFailure -> Failed (10 rows < 1000). No training job was started.")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
