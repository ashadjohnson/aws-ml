"""Optional AWS step: terraform apply, upload the lake, run the Glue crawler."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from aws_ml_course.labkit import aws_client, aws_guard, resource_prefix, terraform, write_json


def main():
    region = os.environ.get("AWS_REGION", "us-east-1")
    tf_vars = {"region": region, "prefix": resource_prefix()}
    s3 = aws_client("s3", "Deploy S3 + Glue + Athena with Terraform", ["terraform/main.tf resources"])
    terraform("terraform", "init", "-input=false")
    terraform("terraform", "apply", "-auto-approve", "-input=false", variables=tf_vars)
    outputs = json.loads(subprocess.run(["terraform", "output", "-json"], cwd="terraform", capture_output=True,
                                        text=True, check=True).stdout)
    info = {k: v["value"] for k, v in outputs.items()} | {"region": region}
    write_json("output/aws_resources.json", info)
    root = Path("output/lake/churn")
    files = sorted(root.rglob("*.parquet"))
    for f in files:
        s3.upload_file(str(f), info["bucket"], "curated/churn/" + f.relative_to(root).as_posix())
    print(f"uploaded {len(files)} files to s3://{info['bucket']}/curated/churn/")
    glue = aws_client("glue", "Start the Glue crawler", [info["crawler"]])
    glue.start_crawler(Name=info["crawler"])
    print("crawler started (takes ~1-2 minutes)...")
    while glue.get_crawler(Name=info["crawler"])["Crawler"]["State"] != "READY":
        time.sleep(15)
        print("  ...still crawling")
    tables = glue.get_tables(DatabaseName=info["database"])["TableList"]
    for t in tables:
        print(f"Glue table {t['Name']}: {len(t['StorageDescriptor']['Columns'])} columns, "
              f"partition keys {[k['Name'] for k in t.get('PartitionKeys', [])]}")
    print("Compare with output/glue_table.json from step 2.")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
