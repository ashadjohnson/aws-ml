"""Build the retraining pipeline with the SageMaker Python SDK (v2) and upsert it. Creating or updating a pipeline
definition is free; each EXECUTION runs billable Processing and Training jobs (about $0.05 on ml.m5.large).

  Preprocess (Processing) -> Train (Training, sklearn 1.2 container) -> Evaluate (Processing, PropertyFile)
    -> Condition: PR-AUC >= MinPrAuc -> Register (model package, PendingManualApproval) | Fail

The serving code registered with the model is Capstone 3's inference.py (same handlers you contract-tested).
Needs: uv sync --extra sagemaker, MLA_SAGEMAKER_ROLE_ARN, and the Terraform stack from deploy_aws.py.
"""
import json
import shutil
import sys
from pathlib import Path

from features import FEATURES

from aws_ml_course.container_scripts import DIRECTORY, SKLEARN_FRAMEWORK_VERSION
from aws_ml_course.labkit import tags_list

P3_INFERENCE = Path("../project-03-model-deployment/src/inference.py")
PARAMS = {"learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 40, "max_iter": 200, "class_weight": "balanced",
          "random_state": 0}


def build(role: str, bucket: str, pipeline_name: str, group: str):
    from sagemaker.inputs import TrainingInput
    from sagemaker.model_metrics import MetricsSource, ModelMetrics
    from sagemaker.processing import ProcessingInput, ProcessingOutput
    from sagemaker.sklearn.estimator import SKLearn
    from sagemaker.sklearn.model import SKLearnModel
    from sagemaker.sklearn.processing import SKLearnProcessor
    from sagemaker.workflow.condition_step import ConditionStep
    from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
    from sagemaker.workflow.fail_step import FailStep
    from sagemaker.workflow.functions import JsonGet, Join
    from sagemaker.workflow.model_step import ModelStep
    from sagemaker.workflow.parameters import ParameterFloat, ParameterString
    from sagemaker.workflow.pipeline import Pipeline
    from sagemaker.workflow.pipeline_context import PipelineSession
    from sagemaker.workflow.properties import PropertyFile
    from sagemaker.workflow.steps import ProcessingStep, TrainingStep

    if not P3_INFERENCE.exists():
        sys.exit("Capstone 3's src/inference.py is needed as the serving code. Check out the full repository.")
    serving = Path("output/serving")
    serving.mkdir(parents=True, exist_ok=True)
    shutil.copy(P3_INFERENCE, serving / "inference.py")

    ps = PipelineSession(default_bucket=bucket)
    input_data = ParameterString("InputData", default_value=f"s3://{bucket}/data/monthly/")
    min_pr_auc = ParameterFloat("MinPrAuc", default_value=0.15)
    processor = SKLearnProcessor(framework_version=SKLEARN_FRAMEWORK_VERSION, role=role, instance_type="ml.m5.large",
                                 instance_count=1, base_job_name=f"{pipeline_name}-proc", sagemaker_session=ps)

    pre = ProcessingStep("Preprocess", step_args=processor.run(
        code="src/container/preprocess.py",
        inputs=[ProcessingInput(source=input_data, destination="/opt/ml/processing/input")],
        outputs=[ProcessingOutput(output_name=n, source=f"/opt/ml/processing/{n}") for n in ("train", "validation", "test")]))

    est = SKLearn(entry_point="sklearn_train.py", source_dir=str(DIRECTORY), framework_version=SKLEARN_FRAMEWORK_VERSION,
                  role=role, instance_type="ml.m5.large", instance_count=1, base_job_name=f"{pipeline_name}-train",
                  output_path=f"s3://{bucket}/models", sagemaker_session=ps,
                  hyperparameters={"target": "0", "numeric": ",".join(FEATURES), "model": "hgb", "params": json.dumps(PARAMS)})
    train = TrainingStep("Train", step_args=est.fit({"train": TrainingInput(
        pre.properties.ProcessingOutputConfig.Outputs["train"].S3Output.S3Uri, content_type="text/csv")}))

    evaluation = PropertyFile(name="Evaluation", output_name="evaluation", path="evaluation.json")
    evaluate = ProcessingStep("Evaluate", property_files=[evaluation], step_args=processor.run(
        code="src/container/evaluate.py",
        inputs=[ProcessingInput(source=train.properties.ModelArtifacts.S3ModelArtifacts, destination="/opt/ml/processing/model"),
                ProcessingInput(source=pre.properties.ProcessingOutputConfig.Outputs["test"].S3Output.S3Uri,
                                destination="/opt/ml/processing/test")],
        outputs=[ProcessingOutput(output_name="evaluation", source="/opt/ml/processing/evaluation")]))

    model = SKLearnModel(model_data=train.properties.ModelArtifacts.S3ModelArtifacts, role=role, entry_point="inference.py",
                         source_dir=str(serving), framework_version=SKLEARN_FRAMEWORK_VERSION, sagemaker_session=ps)
    metrics = ModelMetrics(model_statistics=MetricsSource(content_type="application/json", s3_uri=Join(on="/", values=[
        evaluate.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output.S3Uri, "evaluation.json"])))
    register = ModelStep("Register", step_args=model.register(
        content_types=["text/csv", "application/json"], response_types=["application/json", "text/csv"],
        inference_instances=["ml.m5.large"], transform_instances=["ml.m5.large"], model_package_group_name=group,
        approval_status="PendingManualApproval", model_metrics=metrics))
    fail = FailStep("BelowFloor", error_message=Join(on=" ", values=["Test PR-AUC is below MinPrAuc", min_pr_auc]))
    condition = ConditionStep("CheckPrAuc", conditions=[ConditionGreaterThanOrEqualTo(
        left=JsonGet(step_name=evaluate.name, property_file=evaluation, json_path="metrics.pr_auc.value"), right=min_pr_auc)],
        if_steps=[register], else_steps=[fail])
    return Pipeline(name=pipeline_name, parameters=[input_data, min_pr_auc], steps=[pre, train, evaluate, condition],
                    sagemaker_session=ps)


def upsert(role: str, bucket: str, pipeline_name: str, group: str) -> dict:
    pipeline = build(role, bucket, pipeline_name, group)
    definition = json.loads(pipeline.definition())
    Path("output").mkdir(exist_ok=True)
    Path("output/sagemaker_pipeline_definition.json").write_text(json.dumps(definition, indent=2))
    pipeline.upsert(role_arn=role, tags=tags_list({"Capstone": "P4"}))
    print(f"pipeline {pipeline_name} upserted: steps {[s['Name'] for s in definition['Steps']]} "
          "(definition in output/sagemaker_pipeline_definition.json)")
    return definition
