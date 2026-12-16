"""Step 4 - the CreateTrainingJob request the SageMaker SDK sends for this script (annotated)."""
import json
import time

from aws_ml_course.labkit import heading, out, resource_prefix, write_json

region = "us-east-1"
try:
    from sagemaker import image_uris
    image = image_uris.retrieve("sklearn", region, version="1.2-1", instance_type="ml.m5.large")
except Exception:
    image = f"<account>.dkr.ecr.{region}.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"
bucket = f"{resource_prefix()}-d2l04-<account>-{region}"
job = f"{resource_prefix()}-churn-{time.strftime('%Y%m%d-%H%M%S')}"
request = {
    "TrainingJobName": job,
    "AlgorithmSpecification": {"TrainingImage": image, "TrainingInputMode": "File",
                               "MetricDefinitions": [{"Name": "validation:auc", "Regex": "validation:auc=([0-9.]+)"}]},
    "HyperParameters": {"learning-rate": "0.05", "max-iter": "300",
                        "sagemaker_program": "train.py",
                        "sagemaker_submit_directory": f"s3://{bucket}/code/sourcedir.tar.gz"},
    "RoleArn": "arn:aws:iam::<account>:role/<sagemaker-execution-role>",
    "InputDataConfig": [
        {"ChannelName": "train", "ContentType": "text/csv", "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": f"s3://{bucket}/data/train/", "S3DataDistributionType": "FullyReplicated"}}},
        {"ChannelName": "validation", "ContentType": "text/csv", "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": f"s3://{bucket}/data/validation/", "S3DataDistributionType": "FullyReplicated"}}}],
    "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/output/", "KmsKeyId": "<optional-kms-key-arn>"},
    "ResourceConfig": {"InstanceType": "ml.m5.large", "InstanceCount": 1, "VolumeSizeInGB": 10,
                       "VolumeKmsKeyId": "<optional-kms-key-arn>"},
    "StoppingCondition": {"MaxRuntimeInSeconds": 900, "MaxWaitTimeInSeconds": 1800},
    "EnableManagedSpotTraining": True,
    "CheckpointConfig": {"S3Uri": f"s3://{bucket}/checkpoints/", "LocalPath": "/opt/ml/checkpoints"},
    "VpcConfig": {"SecurityGroupIds": ["<optional-sg>"], "Subnets": ["<optional-private-subnet>"]},
    "EnableNetworkIsolation": False,
    "EnableInterContainerTrafficEncryption": False,
    "Tags": [{"Key": "Project", "Value": "mla-academy"}, {"Key": "ManagedBy", "Value": "aws-ml-course"}],
}
notes = {
    "TrainingInputMode": "File copies data to the volume; FastFile streams from S3 on demand; Pipe streams (legacy)",
    "S3DataDistributionType": "FullyReplicated copies all data to every instance; ShardedByS3Key splits it",
    "MaxWaitTimeInSeconds": "Spot only: total time incl. waiting for capacity; must be >= MaxRuntimeInSeconds",
    "CheckpointConfig": "Spot interruptions resume from checkpoints synced from /opt/ml/checkpoints",
    "VpcConfig": "Optional: run in your private subnets (lesson D4-L07)",
}
write_json(out("create_training_job.json"), request)
heading("CreateTrainingJob request (output/create_training_job.json)")
print(json.dumps(request, indent=2)[:1800] + "\n  ...")
heading("Field notes")
for k, v in notes.items():
    print(f"- {k}: {v}")
