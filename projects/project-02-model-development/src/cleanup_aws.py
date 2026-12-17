"""Delete the data and model artifacts the AMT step uploaded to s3://MLA_BUCKET/p2/ (asks you to type 'delete').

Training and tuning jobs stop billing when they finish, so the S3 objects are the only thing left behind.
Your bucket itself is kept.
"""
import os
import sys

from aws_ml_course.labkit import aws_guard, require_aws_confirmation

PREFIX = "p2/"


def delete_prefix(s3, bucket: str, prefix: str) -> int:
    deleted = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
        if keys:
            s3.delete_objects(Bucket=bucket, Delete={"Objects": keys})
            deleted += len(keys)
    return deleted


def main():
    bucket = os.environ.get("MLA_BUCKET")
    if not bucket:
        print("MLA_BUCKET is not set - nothing to clean up in AWS.")
        return
    require_aws_confirmation("Delete P2 tuning artifacts", [f"all objects under s3://{bucket}/{PREFIX} (the bucket is kept)"],
                             destructive=True)
    import boto3

    print(f"deleted {delete_prefix(boto3.client('s3'), bucket, PREFIX)} objects under s3://{bucket}/{PREFIX}")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
