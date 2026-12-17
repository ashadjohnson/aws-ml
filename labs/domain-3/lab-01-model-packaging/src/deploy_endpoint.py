"""Optional AWS step: train in the SageMaker scikit-learn container, deploy a real-time endpoint with this lab's
inference.py, invoke it, then delete everything.

Why train in the container? A model pickled by your local scikit-learn (for example 1.10) cannot be unpickled by the
scikit-learn 1.2 serving container. Training where you serve avoids version skew; the handlers are the same."""
import os
import sys
from pathlib import Path

from aws_ml_course.datasets import make_churn
from aws_ml_course.labkit import aws_client, aws_guard, out, resource_prefix, tags_list, train_sklearn_in_container, write_json

sys.path.insert(0, "src")
from inference import FEATURES  # noqa: E402


def main():
    role = os.environ.get("MLA_SAGEMAKER_ROLE_ARN") or sys.exit("Set MLA_SAGEMAKER_ROLE_ARN first.")
    try:
        from sagemaker.serializers import CSVSerializer
        from sagemaker.session import Session
    except ImportError:
        raise SystemExit("Install the SageMaker SDK: uv pip install -e '.[sagemaker]'")
    import boto3

    region = os.environ.get("AWS_REGION") or boto3.session.Session().region_name
    account = boto3.client("sts").get_caller_identity()["Account"]
    bucket, name = f"{resource_prefix()}-d3l01-{account}-{region}", f"{resource_prefix()}-d3l01"
    s3 = aws_client("s3", "Train in the SageMaker sklearn container (~$0.01), then create a real-time endpoint (ml.m5.large)",
                    [f"s3://{bucket}", f"training job {name}-*", f"endpoint {name}"])
    try:
        s3.head_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        s3.create_bucket(Bucket=bucket, **({} if region == "us-east-1" else
                                           {"CreateBucketConfiguration": {"LocationConstraint": region}}))
    write_json("output/aws_resources.json", {"bucket": bucket, "endpoint": name, "region": region})
    df = make_churn(n=6000, seed=99).drop_duplicates("customer_id")
    df[[*FEATURES, "churned"]].to_csv(out("train_container.csv"), index=False)
    est = train_sklearn_in_container(role, bucket, "d3l01", out("train_container.csv"),
                                     {"target": "churned", "numeric": ",".join(FEATURES[:4]),
                                      "categorical": ",".join(FEATURES[4:]), "model": "logistic"},
                                     name, Session(default_bucket=bucket))
    model = est.create_model(entry_point="inference.py", source_dir="src", name=name)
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
