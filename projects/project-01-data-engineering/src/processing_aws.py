"""Optional AWS step (billable, about $0.02): run src/processing_features.py as a SageMaker Processing job.

Needs the sagemaker extra (uv sync --extra sagemaker), MLA_SAGEMAKER_ROLE_ARN and a deployed P1 bucket.
"""
import json
import os
import sys
from pathlib import Path

from aws_ml_course.labkit import aws_guard, require_aws_confirmation, resource_prefix


def main():
    info = json.loads(Path("output/aws_resources.json").read_text()) if Path("output/aws_resources.json").exists() \
        else sys.exit("Deploy P1 first (step 6).")
    role = os.environ.get("MLA_SAGEMAKER_ROLE_ARN") or sys.exit("Set MLA_SAGEMAKER_ROLE_ARN first.")
    try:
        from sagemaker.sklearn.processing import SKLearnProcessor
        from sagemaker.processing import ProcessingInput, ProcessingOutput
    except ImportError:
        sys.exit("Install the SageMaker SDK: uv sync --extra sagemaker")
    require_aws_confirmation("SageMaker Processing job on 1 x ml.m5.large (~3 minutes, about $0.02)",
                             [f"processing job {resource_prefix()}-p1-features-*", f"s3://{info['bucket']}/features/"])
    proc = SKLearnProcessor(framework_version="1.2-1", role=role, instance_type="ml.m5.large", instance_count=1,
                            base_job_name=f"{resource_prefix()}-p1-features",
                            tags=[{"Key": "Project", "Value": "mla-academy"}, {"Key": "ManagedBy", "Value": "aws-ml-course"}])
    proc.run(code="src/processing_features.py",
             inputs=[ProcessingInput(source=f"s3://{info['bucket']}/curated/transactions/",
                                     destination="/opt/ml/processing/input")],
             outputs=[ProcessingOutput(source="/opt/ml/processing/output",
                                       destination=f"s3://{info['bucket']}/features/")])
    print(f"features written to s3://{info['bucket']}/features/ (job ends and stops billing automatically)")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
