"""Optional AWS step (billable, about $0.30): the same tuning problem with SageMaker Automatic Model Tuning
and the built-in XGBoost algorithm (Bayesian strategy, 8 jobs, 2 in parallel, ml.m5.large).

Needs: uv sync --extra sagemaker, MLA_SAGEMAKER_ROLE_ARN and MLA_BUCKET (an S3 bucket you own).
"""
import os
import sys

from aws_ml_course.labkit import aws_guard, require_aws_confirmation, resource_prefix


def main():
    role = os.environ.get("MLA_SAGEMAKER_ROLE_ARN") or sys.exit("Set MLA_SAGEMAKER_ROLE_ARN first.")
    bucket = os.environ.get("MLA_BUCKET") or sys.exit("Set MLA_BUCKET to an S3 bucket you own.")
    try:
        import sagemaker
        from sagemaker.estimator import Estimator
        from sagemaker.inputs import TrainingInput
        from sagemaker.tuner import ContinuousParameter, HyperparameterTuner, IntegerParameter
    except ImportError:
        sys.exit("Install the SageMaker SDK: uv sync --extra sagemaker")
    require_aws_confirmation("SageMaker AMT: 8 XGBoost training jobs on ml.m5.large, 2 at a time (~25 min, about $0.30)",
                             [f"tuning job {resource_prefix()}-p2-*", f"s3://{bucket}/p2/"])
    session = sagemaker.Session()
    prefix = f"s3://{bucket}/p2"
    train = session.upload_data("output/data/train.csv", bucket=bucket, key_prefix="p2/data/train")
    val = session.upload_data("output/data/validation.csv", bucket=bucket, key_prefix="p2/data/validation")
    image = sagemaker.image_uris.retrieve("xgboost", session.boto_region_name, version="1.7-1")
    est = Estimator(image_uri=image, role=role, instance_count=1, instance_type="ml.m5.large",
                    output_path=f"{prefix}/models", base_job_name=f"{resource_prefix()}-p2-xgb",
                    tags=[{"Key": "Project", "Value": "mla-academy"}, {"Key": "ManagedBy", "Value": "aws-ml-course"}],
                    hyperparameters={"objective": "binary:logistic", "eval_metric": "aucpr", "num_round": 300,
                                     "early_stopping_rounds": 20, "scale_pos_weight": 45})
    tuner = HyperparameterTuner(est, objective_metric_name="validation:aucpr", objective_type="Maximize",
                                hyperparameter_ranges={"eta": ContinuousParameter(0.01, 0.3, scaling_type="Logarithmic"),
                                                       "max_depth": IntegerParameter(3, 8),
                                                       "min_child_weight": ContinuousParameter(1, 20),
                                                       "lambda": ContinuousParameter(0.001, 10, scaling_type="Logarithmic")},
                                strategy="Bayesian", max_jobs=8, max_parallel_jobs=2, base_tuning_job_name=f"{resource_prefix()}-p2")
    tuner.fit({"train": TrainingInput(train, content_type="text/csv"), "validation": TrainingInput(val, content_type="text/csv")})
    best = tuner.best_training_job()
    print(f"best training job: {best}")
    print(tuner.analytics().dataframe().sort_values("FinalObjectiveValue", ascending=False).head().to_string())
    print("Training jobs stop billing when they finish. Compare validation:aucpr with output/best_params.json.")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
