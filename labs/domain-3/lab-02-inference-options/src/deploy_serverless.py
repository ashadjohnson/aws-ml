"""Optional AWS step: serverless endpoint (2048 MB, max concurrency 2) -> invoke -> delete.

The model is trained in the SageMaker scikit-learn container (one short training job) so the serving
container can load it: a model pickled by your local scikit-learn version would not unpickle there."""
import os
import sys

from aws_ml_course.datasets import make_churn
from aws_ml_course.labkit import aws_client, aws_guard, out, resource_prefix, tags_list, train_sklearn_in_container, write_json
from model_utils import FEATURES


def main():
    role = os.environ.get("MLA_SAGEMAKER_ROLE_ARN") or sys.exit("Set MLA_SAGEMAKER_ROLE_ARN first.")
    try:
        from sagemaker.serverless import ServerlessInferenceConfig
        from sagemaker.session import Session
    except ImportError:
        raise SystemExit("Install the SageMaker SDK: uv pip install -e '.[sagemaker]'")
    import boto3

    region = os.environ.get("AWS_REGION") or boto3.session.Session().region_name
    account = boto3.client("sts").get_caller_identity()["Account"]
    bucket, name = f"{resource_prefix()}-d3l02-{account}-{region}", f"{resource_prefix()}-d3l02"
    s3 = aws_client("s3", "Train in the SageMaker sklearn container (~$0.01), then create a serverless endpoint",
                    [f"s3://{bucket}", f"training job {name}-*", f"endpoint {name}"])
    try:
        s3.head_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        s3.create_bucket(Bucket=bucket, **({} if region == "us-east-1" else
                                           {"CreateBucketConfiguration": {"LocationConstraint": region}}))
    write_json("output/aws_resources.json", {"bucket": bucket, "endpoint": name})
    make_churn(n=5000, seed=17, dirty=False)[[*FEATURES, "churned"]].to_csv(out("train_container.csv"), index=False)
    est = train_sklearn_in_container(role, bucket, "d3l02", out("train_container.csv"),
                                     {"target": "churned", "numeric": ",".join(FEATURES), "model": "hgb",
                                      "params": '{"max_iter": 150, "random_state": 0}'}, name, Session(default_bucket=bucket))
    model = est.create_model(entry_point="inference.py", source_dir="src", name=name)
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
