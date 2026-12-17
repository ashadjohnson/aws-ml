"""Delete everything deploy_aws.py created (asks you to type 'delete')."""
import sys
from pathlib import Path

from aws_ml_course.labkit import aws_guard, out, read_json, require_aws_confirmation


def teardown(name: str, sm, aas, delete_data: bool = False, s3=None, bucket: str = "", prefix: str = "") -> None:
    resource_id = f"endpoint/{name}/variant/AllTraffic"
    try:
        aas.deregister_scalable_target(ServiceNamespace="sagemaker", ResourceId=resource_id,
                                       ScalableDimension="sagemaker:variant:DesiredInstanceCount")
        print(f"deregistered auto scaling target {resource_id}")
    except aas.exceptions.ObjectNotFoundException:
        pass
    for kind, call in (("endpoint", sm.delete_endpoint), ("endpoint config", sm.delete_endpoint_config), ("model", sm.delete_model)):
        key = {"endpoint": "EndpointName", "endpoint config": "EndpointConfigName", "model": "ModelName"}[kind]
        try:
            call(**{key: name})
            print(f"deleted {kind} {name}")
        except sm.exceptions.ClientError as exc:
            print(f"{kind} {name}: {exc.response['Error']['Message']}")
    if delete_data and s3 and bucket and prefix:
        deleted = 0
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys:
                s3.delete_objects(Bucket=bucket, Delete={"Objects": keys})
                deleted += len(keys)
        print(f"deleted {deleted} objects under s3://{bucket}/{prefix}")


def main():
    path = out("aws_resources.json")
    if not Path(path).exists():
        print("No output/aws_resources.json - nothing recorded to destroy.")
        return
    res = read_json(path)
    require_aws_confirmation("Destroy P3 resources", [f"endpoint, endpoint config, model and scaling target {res['endpoint']}",
                             f"all objects under s3://{res['bucket']}/{res['prefix']} (your bucket itself is kept)"],
                             destructive=True)
    import boto3

    teardown(res["endpoint"], boto3.client("sagemaker"), boto3.client("application-autoscaling"), delete_data=True,
             s3=boto3.client("s3"), bucket=res["bucket"], prefix=res["prefix"])
    Path(path).unlink()


if __name__ == "__main__":
    sys.exit(aws_guard(main))
