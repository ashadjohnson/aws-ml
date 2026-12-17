"""Delete the lab bucket (all object versions) created by upload_s3.py."""
import sys
from pathlib import Path

from aws_ml_course.labkit import aws_client, aws_guard, read_json


def main():
    info_path = Path("output/aws_upload.json")
    if not info_path.exists():
        print("No output/aws_upload.json - nothing recorded as created by this lab.")
        return
    bucket = read_json(info_path)["bucket"]
    s3 = aws_client("s3", f"DELETE bucket {bucket} and all object versions", [f"s3://{bucket}"], destructive=True)
    paginator = s3.get_paginator("list_object_versions")
    deleted = 0
    for page in paginator.paginate(Bucket=bucket):
        objs = [{"Key": v["Key"], "VersionId": v["VersionId"]} for v in page.get("Versions", []) + page.get("DeleteMarkers", [])]
        if objs:
            s3.delete_objects(Bucket=bucket, Delete={"Objects": objs})
            deleted += len(objs)
    s3.delete_bucket(Bucket=bucket)
    info_path.unlink()
    print(f"deleted {deleted} object versions and bucket {bucket}")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
