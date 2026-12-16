"""Optional AWS step: run a partition-pruned query through the lab workgroup and report bytes scanned."""
import sys
import time
from pathlib import Path

from aws_ml_course.labkit import aws_client, aws_guard, read_json


def run(athena, sql, info):
    qid = athena.start_query_execution(QueryString=sql, WorkGroup=info["workgroup"],
                                       QueryExecutionContext={"Database": info["database"]})["QueryExecutionId"]
    while True:
        q = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]
        if q["Status"]["State"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
            return q, qid
        time.sleep(1)


def main():
    if not Path("output/aws_resources.json").exists():
        raise SystemExit("Run the deploy step first (output/aws_resources.json missing).")
    info = read_json("output/aws_resources.json")
    athena = aws_client("athena", "Run two small Athena queries", [f"workgroup {info['workgroup']}"])
    for sql in ["SELECT plan, avg(churned) AS churn_rate, count(*) AS n FROM churn GROUP BY plan",
                "SELECT plan, avg(churned) AS churn_rate FROM churn WHERE region = 'us-east' "
                "AND signup_month = '2025-06' GROUP BY plan"]:
        q, qid = run(athena, sql, info)
        stats = q.get("Statistics", {})
        print(f"\n{sql}\n  state={q['Status']['State']} scanned={stats.get('DataScannedInBytes')} bytes "
              f"time={stats.get('TotalExecutionTimeInMillis')} ms")
        if q["Status"]["State"] == "SUCCEEDED":
            for row in athena.get_query_results(QueryExecutionId=qid)["ResultSet"]["Rows"][:6]:
                print("  ", [c.get("VarCharValue") for c in row["Data"]])
        else:
            print("  reason:", q["Status"].get("StateChangeReason"))


if __name__ == "__main__":
    sys.exit(aws_guard(main))
