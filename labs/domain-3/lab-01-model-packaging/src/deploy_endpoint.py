"""Optional AWS step: deploy model.tar.gz to a real-time endpoint, invoke it, then delete everything."""
import os
import sys
from pathlib import Path

from aws_ml_course.labkit import aws_client, aws_guard, resource_prefix, tags_list, write_json


def main():
    role = os.environ.get("MLA_SAGEMAKER_ROLE_ARN") or sys.exit("Set MLA_SAGEMAKER_ROLE_ARN first.")
    try:
        from sagemaker.serializers import CSVSerializer
        from sagemaker.session import Session
        from sagemaker.sklearn.model import SKLearnModel
    except ImportError:
        raise SystemExit("Install the SageMaker SDK: uv pip install -e '.[sagemaker]'")
    import boto3

    region = os.environ.get("AWS_REGION") or boto3.session.Session().region_name
    account = boto3.client("sts").get_caller_identity()["Account"]
    bucket, name = f"{resource_prefix()}-d3l01-{account}-{region}", f"{resource_prefix()}-d3l01"
    s3 = aws_client("s3", "Upload model and create a real-time endpoint", [f"s3://{bucket}", f"endpoint {name}"])
    try:
        s3.head_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        s3.create_bucket(Bucket=bucket, **({} if region == "us-east-1" else
                                           {"CreateBucketConfiguration": {"LocationConstraint": region}}))
    write_json("output/aws_resources.json", {"bucket": bucket, "endpoint": name, "region": region})
    s3.upload_file("output/model.tar.gz", bucket, "models/churn/model.tar.gz")
    model = SKLearnModel(model_data=f"s3://{bucket}/models/churn/model.tar.gz", role=role, entry_point="inference.py",
                         source_dir="src", framework_version="1.2-1", name=name,
                         sagemaker_session=Session(default_bucket=bucket))
    predictor = model.deploy(initial_instance_count=1, instance_type="ml.m5.large", endpoint_name=name,
                             serializer=CSVSerializer(), tags=tags_list({"Lab": "D3-L01-LAB"}))
    try:
        print("prediction:", predictor.predict(Path("output/sample.csv").read_text(),
                                               initial_args={"ContentType": "text/csv", "Accept": "application/json"}))
    finally:
        predictor.delete_endpoint(delete_endpoint_config=True)
        predictor.delete_model()
        print(f"deleted endpoint, endpoint config and model {name}")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
