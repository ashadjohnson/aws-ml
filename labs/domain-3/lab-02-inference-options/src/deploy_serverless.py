"""Optional AWS step: serverless endpoint (2048 MB, max concurrency 2) -> invoke -> delete."""
import os
import sys
import tarfile

from aws_ml_course.labkit import aws_client, aws_guard, resource_prefix, tags_list, write_json
from model_utils import get_model


def main():
    role = os.environ.get("MLA_SAGEMAKER_ROLE_ARN") or sys.exit("Set MLA_SAGEMAKER_ROLE_ARN first.")
    try:
        from sagemaker.serverless import ServerlessInferenceConfig
        from sagemaker.session import Session
        from sagemaker.sklearn.model import SKLearnModel
    except ImportError:
        raise SystemExit("Install the SageMaker SDK: uv pip install -e '.[sagemaker]'")
    import boto3

    get_model()
    with tarfile.open("output/model.tar.gz", "w:gz") as tar:
        tar.add("output/model/model.joblib", arcname="model.joblib")
    region = os.environ.get("AWS_REGION") or boto3.session.Session().region_name
    account = boto3.client("sts").get_caller_identity()["Account"]
    bucket, name = f"{resource_prefix()}-d3l02-{account}-{region}", f"{resource_prefix()}-d3l02"
    s3 = aws_client("s3", "Create a serverless endpoint", [f"s3://{bucket}", f"endpoint {name}"])
    try:
        s3.head_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        s3.create_bucket(Bucket=bucket, **({} if region == "us-east-1" else
                                           {"CreateBucketConfiguration": {"LocationConstraint": region}}))
    write_json("output/aws_resources.json", {"bucket": bucket, "endpoint": name})
    s3.upload_file("output/model.tar.gz", bucket, "model/model.tar.gz")
    model = SKLearnModel(model_data=f"s3://{bucket}/model/model.tar.gz", role=role, entry_point="inference.py",
                         source_dir="src", framework_version="1.2-1", name=name,
                         sagemaker_session=Session(default_bucket=bucket))
    predictor = model.deploy(serverless_inference_config=ServerlessInferenceConfig(memory_size_in_mb=2048, max_concurrency=2),
                             endpoint_name=name, tags=tags_list({"Lab": "D3-L02-LAB"}))
    try:
        rt = boto3.client("sagemaker-runtime")
        for attempt in ("cold", "warm"):
            import time
            t0 = time.perf_counter()
            r = rt.invoke_endpoint(EndpointName=name, ContentType="text/csv", Body="12,39.0,20.5,1\n3,69.0,2.0,5")
            print(f"{attempt} call: {time.perf_counter() - t0:.2f}s -> {r['Body'].read().decode()}")
    finally:
        predictor.delete_endpoint(delete_endpoint_config=True)
        predictor.delete_model()
        print(f"deleted serverless endpoint {name}")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
