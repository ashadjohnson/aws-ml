"""Optional AWS step: render the SageMaker pipeline definition JSON and upsert it (no execution, no jobs).

Requires MLA_SAGEMAKER_ROLE_ARN. Executions would be billable; this script never starts one.
"""
import argparse
import json
import os
import sys

from aws_ml_course.labkit import aws_client, aws_guard, resource_prefix, tags_list, write_json

IMAGE = "<sklearn-image-uri-for-your-region>"


def definition(role: str, bucket: str) -> dict:
    proc_res = {"ClusterConfig": {"InstanceCount": 1, "InstanceType": "ml.m5.large", "VolumeSizeInGB": 10}}
    return {
        "Version": "2020-12-01",
        "Parameters": [{"Name": "AucThreshold", "Type": "Float", "DefaultValue": 0.60},
                       {"Name": "MaxIter", "Type": "Integer", "DefaultValue": 100},
                       {"Name": "InputData", "Type": "String", "DefaultValue": f"s3://{bucket}/raw/churn.csv"}],
        "PipelineExperimentConfig": {"ExperimentName": {"Get": "Execution.PipelineName"},
                                     "TrialName": {"Get": "Execution.PipelineExecutionId"}},
        "Steps": [
            {"Name": "Process", "Type": "Processing", "Arguments": {
                "ProcessingResources": proc_res, "RoleArn": role,
                "AppSpecification": {"ImageUri": IMAGE, "ContainerEntrypoint": ["python3", "/opt/ml/processing/code/preprocess.py"]},
                "ProcessingInputs": [{"InputName": "input", "S3Input": {"S3Uri": {"Get": "Parameters.InputData"},
                                      "LocalPath": "/opt/ml/processing/input", "S3DataType": "S3Prefix", "S3InputMode": "File"}}],
                "ProcessingOutputConfig": {"Outputs": [{"OutputName": n, "S3Output": {"S3Uri": f"s3://{bucket}/{n}/",
                                           "LocalPath": f"/opt/ml/processing/{n}", "S3UploadMode": "EndOfJob"}}
                                          for n in ("train", "validation", "test")]}},
             "CacheConfig": {"Enabled": True, "ExpireAfter": "P30D"}},
            {"Name": "Train", "Type": "Training", "Arguments": {
                "AlgorithmSpecification": {"TrainingImage": IMAGE, "TrainingInputMode": "File"},
                "HyperParameters": {"max-iter": {"Std:Join": {"On": "", "Values": [{"Get": "Parameters.MaxIter"}]}}},
                "RoleArn": role, "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/models/"},
                "ResourceConfig": {"InstanceCount": 1, "InstanceType": "ml.m5.large", "VolumeSizeInGB": 10},
                "StoppingCondition": {"MaxRuntimeInSeconds": 900},
                "InputDataConfig": [{"ChannelName": "train", "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix",
                    "S3Uri": {"Get": "Steps.Process.ProcessingOutputConfig.Outputs['train'].S3Output.S3Uri"}}}}]}},
            {"Name": "Evaluate", "Type": "Processing", "Arguments": {
                "ProcessingResources": proc_res, "RoleArn": role,
                "AppSpecification": {"ImageUri": IMAGE, "ContainerEntrypoint": ["python3", "/opt/ml/processing/code/evaluate.py"]},
                "ProcessingInputs": [
                    {"InputName": "model", "S3Input": {"S3Uri": {"Get": "Steps.Train.ModelArtifacts.S3ModelArtifacts"},
                     "LocalPath": "/opt/ml/processing/model", "S3DataType": "S3Prefix", "S3InputMode": "File"}},
                    {"InputName": "test", "S3Input": {"S3Uri": {"Get": "Steps.Process.ProcessingOutputConfig.Outputs['test'].S3Output.S3Uri"},
                     "LocalPath": "/opt/ml/processing/test", "S3DataType": "S3Prefix", "S3InputMode": "File"}}],
                "ProcessingOutputConfig": {"Outputs": [{"OutputName": "evaluation", "S3Output": {
                    "S3Uri": f"s3://{bucket}/evaluation/", "LocalPath": "/opt/ml/processing/evaluation", "S3UploadMode": "EndOfJob"}}]}},
             "PropertyFiles": [{"PropertyFileName": "Evaluation", "OutputName": "evaluation", "FilePath": "evaluation.json"}]},
            {"Name": "CheckAUC", "Type": "Condition", "Arguments": {
                "Conditions": [{"Type": "GreaterThanOrEqualTo",
                                "LeftValue": {"Std:JsonGet": {"PropertyFile": {"Get": "Steps.Evaluate.PropertyFiles.Evaluation"},
                                                              "Path": "metrics.auc.value"}},
                                "RightValue": {"Get": "Parameters.AucThreshold"}}],
                "IfSteps": [{"Name": "Register", "Type": "RegisterModel", "Arguments": {
                    "ModelPackageGroupName": "churn-model", "ModelApprovalStatus": "PendingManualApproval",
                    "InferenceSpecification": {"Containers": [{"Image": IMAGE, "ModelDataUrl": {
                        "Get": "Steps.Train.ModelArtifacts.S3ModelArtifacts"}}],
                        "SupportedContentTypes": ["text/csv"], "SupportedResponseMIMETypes": ["text/csv"]}}}],
                "ElseSteps": [{"Name": "BelowThreshold", "Type": "Fail", "Arguments": {"ErrorMessage": "AUC below threshold"}}]}},
        ],
        "_note": "Hand-written for teaching. The code paths (/opt/ml/processing/code) and IMAGE must be filled in before an "
                 "execution could succeed; generate production definitions with the SageMaker Python SDK (lesson D3-L06, section 6).",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete", action="store_true")
    a = ap.parse_args()
    name = f"{resource_prefix()}-churn-training"
    if a.delete:
        sm = aws_client("sagemaker", f"DELETE pipeline {name}", [name], destructive=True)
        try:
            sm.delete_pipeline(PipelineName=name)
            print(f"deleted {name}")
        except sm.exceptions.ResourceNotFound:
            print(f"{name} does not exist")
        return
    role = os.environ.get("MLA_SAGEMAKER_ROLE_ARN") or sys.exit("Set MLA_SAGEMAKER_ROLE_ARN first.")
    d = definition(role, f"{resource_prefix()}-pipeline-bucket")
    write_json("output/sagemaker_pipeline_definition.json", d)
    print(json.dumps(d, indent=2)[:1500] + "\n...")
    sm = aws_client("sagemaker", f"Create/update pipeline definition {name} (no execution)", [name])
    body = json.dumps({k: v for k, v in d.items() if not k.startswith("_")})
    try:
        sm.create_pipeline(PipelineName=name, PipelineDefinition=body, RoleArn=role, Tags=tags_list({"Lab": "D3-L06-LAB"}))
        print(f"created pipeline {name}")
    except sm.exceptions.ResourceInUse:
        sm.update_pipeline(PipelineName=name, PipelineDefinition=body, RoleArn=role)
        print(f"updated pipeline {name}")
    print("Not started. Starting an execution would run billable jobs: aws sagemaker start-pipeline-execution ...")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
