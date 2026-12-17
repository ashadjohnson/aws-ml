"""Optional AWS step [Advanced]: deploy the lake with Terraform, land raw files (the Lambda validates them in
AWS), publish the curated table to the Glue Data Catalog and query it with Athena."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from aws_ml_course.labkit import aws_client, aws_guard, require_aws_confirmation, resource_prefix, terraform, write_json


def main():
    region = os.environ.get("AWS_REGION", "us-east-1")
    require_aws_confirmation("Deploy P1 (S3 lake, Lambda validator, Glue database, Athena workgroup) and upload ~5 MB",
                             ["S3 bucket", "Lambda function + IAM role", "Glue database and table", "Athena workgroup"])
    terraform("terraform", "init", "-input=false")
    terraform("terraform", "apply", "-auto-approve", "-input=false", variables={"region": region, "prefix": resource_prefix()})
    outputs = json.loads(subprocess.run(["terraform", "output", "-json"], cwd="terraform", capture_output=True,
                                        text=True, check=True).stdout)
    info = {k: v["value"] for k, v in outputs.items()} | {"region": region}
    write_json("output/aws_resources.json", info)
    s3 = aws_client("s3", "Upload raw and curated files", [info["bucket"]])
    local = Path("output/s3/local-bucket")
    for zone in ("raw", "curated"):
        files = [p for p in (local / zone).rglob("*") if p.is_file()]
        for p in files:
            s3.upload_file(str(p), info["bucket"], p.relative_to(local).as_posix())
        print(f"uploaded {len(files)} files to s3://{info['bucket']}/{zone}/")
    table = json.loads(Path("output/glue_table.json").read_text())
    text = json.dumps(table["TableInput"]).replace("<bucket>", info["bucket"])
    glue = aws_client("glue", "Create the Glue table (partition projection)", [f"{info['database']}.transactions"])
    try:
        glue.create_table(DatabaseName=info["database"], TableInput=json.loads(text))
    except glue.exceptions.AlreadyExistsException:
        glue.update_table(DatabaseName=info["database"], TableInput=json.loads(text))
    athena = aws_client("athena", "Run one Athena query (scans < 1 MB)", [info["workgroup"]])
    q = athena.start_query_execution(QueryString="SELECT merchant_category, avg(is_fraud) AS fraud_rate, count(*) AS n "
                                     f"FROM {info['database']}.transactions WHERE month = '2025-07' GROUP BY 1 ORDER BY 2 DESC",
                                     WorkGroup=info["workgroup"])["QueryExecutionId"]
    while (state := athena.get_query_execution(QueryExecutionId=q)["QueryExecution"]["Status"]["State"]) in ("QUEUED", "RUNNING"):
        time.sleep(2)
    stats = athena.get_query_execution(QueryExecutionId=q)["QueryExecution"]["Statistics"]
    print(f"Athena query {state}; scanned {stats.get('DataScannedInBytes', 0)} bytes")
    for row in athena.get_query_results(QueryExecutionId=q)["ResultSet"]["Rows"]:
        print("  ", [c.get("VarCharValue") for c in row["Data"]])
    time.sleep(5)
    quarantined = s3.list_objects_v2(Bucket=info["bucket"], Prefix="quarantine/").get("KeyCount", 0)
    print(f"Lambda validator quarantined {quarantined} object(s) in AWS (expect 2 files + 2 reason files = 4)")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
