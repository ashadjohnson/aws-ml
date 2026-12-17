"""Optional AWS step: create an encrypted, versioned bucket and upload the Parquet dataset.

Only runs via `aws-ml-course lab run D1-L01-LAB --aws` (after typed confirmation)
or interactively. Uses your default credential chain; nothing is hardcoded.
"""
import os
import sys
from pathlib import Path

from aws_ml_course.labkit import aws_client, aws_guard, out, resource_prefix, tags_list, write_json


def main():
    import boto3

    region = os.environ.get("AWS_REGION") or boto3.session.Session().region_name or "us-east-1"
    account = boto3.client("sts").get_caller_identity()["Account"]
    bucket = f"{resource_prefix()}-d1l01-{account}-{region}"
    s3 = aws_client("s3", f"Create bucket {bucket} and upload the lab dataset", [f"s3://{bucket}"])
    try:
        s3.head_bucket(Bucket=bucket)
        print(f"bucket {bucket} already exists - reusing it")
    except s3.exceptions.ClientError:
        kwargs = {"Bucket": bucket}
        if region != "us-east-1":
            kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
        s3.create_bucket(**kwargs)
        print(f"created bucket {bucket}")
    s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    s3.put_bucket_encryption(Bucket=bucket, ServerSideEncryptionConfiguration={"Rules": [
        {"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "aws:kms"}, "BucketKeyEnabled": True}]})
    s3.put_bucket_versioning(Bucket=bucket, VersioningConfiguration={"Status": "Enabled"})
    s3.put_bucket_tagging(Bucket=bucket, Tagging={"TagSet": tags_list({"Lab": "D1-L01-LAB"})})

    root = out("parquet", "churn")
    keys = []
    for f in sorted(root.rglob("*.parquet")):
        key = "curated/churn/" + str(f.relative_to(root)).replace(os.sep, "/")
        s3.upload_file(str(f), bucket, key)
        keys.append(key)
    head = s3.head_object(Bucket=bucket, Key=keys[0])
    print(f"uploaded {len(keys)} objects")
    print(f"ServerSideEncryption={head.get('ServerSideEncryption')} BucketKeyEnabled={head.get('BucketKeyEnabled')} "
          f"VersionId={head.get('VersionId')}")
    write_json(out("aws_upload.json"), {"bucket": bucket, "region": region, "objects": len(keys),
                                         "encryption": head.get("ServerSideEncryption")})
    print(f"Remember to clean up: aws-ml-course lab cleanup D1-L01-LAB --aws")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
