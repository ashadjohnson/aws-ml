"""Delete the lab bucket (training jobs end on their own and cannot be deleted; they stop billing when done)."""
import sys
from pathlib import Path

from aws_ml_course.labkit import aws_client, aws_guard, read_json


def main():
    p = Path("output/aws_resources.json")
    if not p.exists():
        print("Nothing recorded as created by this lab.")
        return
    bucket = read_json(p)["bucket"]
    s3 = aws_client("s3", f"DELETE bucket {bucket} and its contents", [f"s3://{bucket}"], destructive=True)
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        if page.get("Contents"):
            s3.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": o["Key"]} for o in page["Contents"]]})
    s3.delete_bucket(Bucket=bucket)
    p.unlink()
    print(f"deleted {bucket}")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
