"""Optional AWS step: upload channels and run train.py as a SageMaker training job on managed Spot.

Requires: `uv pip install -e '.[sagemaker]'` and MLA_SAGEMAKER_ROLE_ARN set to an execution role
that can read/write the lab bucket. Nothing is hardcoded; credentials come from your default chain.
"""
import os
import sys

from aws_ml_course.labkit import aws_client, aws_guard, resource_prefix, tags_list, write_json


def main():
    role = os.environ.get("MLA_SAGEMAKER_ROLE_ARN")
    if not role:
        raise SystemExit("Set MLA_SAGEMAKER_ROLE_ARN to your SageMaker execution role ARN first.")
    try:
        from sagemaker.session import Session
        from sagemaker.sklearn.estimator import SKLearn
    except ImportError:
        raise SystemExit("Install the SageMaker SDK: uv pip install -e '.[sagemaker]'")
    import boto3

    region = os.environ.get("AWS_REGION") or boto3.session.Session().region_name
    account = boto3.client("sts").get_caller_identity()["Account"]
    bucket = f"{resource_prefix()}-d2l04-{account}-{region}"
    s3 = aws_client("s3", "Create the lab bucket and run a Spot training job", [f"s3://{bucket}", "training job"])
    try:
        s3.head_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        kw = {} if region == "us-east-1" else {"CreateBucketConfiguration": {"LocationConstraint": region}}
        s3.create_bucket(Bucket=bucket, **kw)
        s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration={k: True for k in (
            "BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets")})
        s3.put_bucket_tagging(Bucket=bucket, Tagging={"TagSet": tags_list({"Lab": "D2-L04-LAB"})})
    write_json("output/aws_resources.json", {"bucket": bucket, "region": region})
    for ch in ("train", "validation"):
        s3.upload_file(f"output/data/{ch}/{ch}.csv", bucket, f"data/{ch}/{ch}.csv")
    est = SKLearn(entry_point="train.py", source_dir="src", framework_version="1.2-1", role=role,
                  instance_type="ml.m5.large", instance_count=1, sagemaker_session=Session(default_bucket=bucket),
                  hyperparameters={"learning-rate": 0.05, "max-iter": 300},
                  metric_definitions=[{"Name": "validation:auc", "Regex": "validation:auc=([0-9.]+)"}],
                  use_spot_instances=True, max_run=900, max_wait=1800,
                  checkpoint_s3_uri=f"s3://{bucket}/checkpoints/", output_path=f"s3://{bucket}/output/",
                  base_job_name=f"{resource_prefix()}-churn", tags=tags_list({"Lab": "D2-L04-LAB"}))
    est.fit({"train": f"s3://{bucket}/data/train/", "validation": f"s3://{bucket}/data/validation/"}, wait=True)
    desc = est.latest_training_job.describe()
    print(f"model artifact: {est.model_data}")
    print(f"BillableTimeInSeconds={desc.get('BillableTimeInSeconds')} TrainingTimeInSeconds={desc.get('TrainingTimeInSeconds')}")
    write_json("output/aws_resources.json", {"bucket": bucket, "region": region,
                                             "job": desc["TrainingJobName"], "model_data": est.model_data})


if __name__ == "__main__":
    sys.exit(aws_guard(main))
