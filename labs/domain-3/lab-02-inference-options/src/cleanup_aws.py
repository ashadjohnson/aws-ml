"""Delete any endpoint/config/model left behind and the lab bucket."""
import sys
from pathlib import Path

from aws_ml_course.labkit import aws_client, aws_guard, read_json


def main():
    p = Path("output/aws_resources.json")
    if not p.exists():
        print("Nothing recorded as created by this lab.")
        return
    info = read_json(p)
    sm = aws_client("sagemaker", f"DELETE endpoint/config/model {info['endpoint']} and bucket {info['bucket']}",
                    [info["endpoint"], info["bucket"]], destructive=True)
    for call, kw in [(sm.delete_endpoint, {"EndpointName": info["endpoint"]}),
                     (sm.delete_endpoint_config, {"EndpointConfigName": info["endpoint"]}),
                     (sm.delete_model, {"ModelName": info["endpoint"]})]:
        try:
            call(**kw)
            print(f"deleted {kw}")
        except sm.exceptions.ClientError as e:
            print(f"skip {kw}: {e.response['Error']['Message']}")
    import boto3
    s3 = boto3.client("s3")
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=info["bucket"]):
        if page.get("Contents"):
            s3.delete_objects(Bucket=info["bucket"], Delete={"Objects": [{"Key": o["Key"]} for o in page["Contents"]]})
    s3.delete_bucket(Bucket=info["bucket"])
    p.unlink()
    print(f"deleted bucket {info['bucket']}")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
