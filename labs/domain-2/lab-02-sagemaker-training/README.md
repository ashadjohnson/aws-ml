# D2-L04-LAB · SageMaker training jobs - script mode contract, local runs, model.tar.gz, CreateTrainingJob, Spot

Accompanies lesson **D2-L04** (SageMaker training jobs). Steps 1-4 run locally and reproduce the exact contract between SageMaker and a training container. Step 5 optionally runs the same script as a real training job on managed Spot capacity.

## Objectives

- Prepare train and validation channels exactly as SageMaker mounts them under /opt/ml/input/data/<channel>
- Run a script-mode training script locally with SageMaker environment variables (SM_MODEL_DIR, SM_CHANNEL_*)
- Emit metrics that a MetricDefinitions regex can parse, and write a failure reason on errors
- Package model.tar.gz and inspect what an endpoint would download
- Read every field of a CreateTrainingJob request including managed Spot and checkpointing
- Optionally run the same script as a real SageMaker training job on Spot capacity

## Prerequisites

- Lesson D2-L04
- Optional AWS step: `uv pip install -e '.[sagemaker]'` and an execution role ARN in MLA_SAGEMAKER_ROLE_ARN

## Packages

`scikit-learn`, `pandas`, `joblib`, `sagemaker (optional)`

## AWS permissions (optional AWS steps only)

- sagemaker:CreateTrainingJob, sagemaker:DescribeTrainingJob, sagemaker:AddTags
- iam:PassRole on the SageMaker execution role
- s3:CreateBucket, s3:PutObject, s3:GetObject, s3:ListBucket, s3:DeleteObject, s3:DeleteBucket
- logs:GetLogEvents (to stream training logs)

## Files

| File | Purpose |
|---|---|
| `src/prepare_data.py` | Step 1: CSV channels under `output/data/{train,validation}/` (label first) |
| `src/train.py` | Script-mode training script: hyperparameters as CLI args, `SM_*` env vars with local fallbacks, metric lines, failure file |
| `src/run_local.py` | Step 2: runs `train.py` with a SageMaker-like environment, parses metrics with MetricDefinitions regexes, runs a failing job |
| `src/package_model.py` | Step 3: `output/model.tar.gz` with files at the root |
| `src/render_request.py` | Step 4: annotated `CreateTrainingJob` request -> `output/create_training_job.json` |
| `src/launch_sagemaker.py` | Step 5 (AWS): SageMaker SDK `SKLearn` estimator with Spot + checkpoints |
| `src/cleanup_aws.py` | Deletes the lab bucket |
| `validate.py` | Checks outputs |

## Configuration

Step 5 needs `MLA_SAGEMAKER_ROLE_ARN` (an execution role trusted by `sagemaker.amazonaws.com` that can read and write the lab bucket) and the optional SageMaker SDK: `uv pip install -e '.[sagemaker]'`. Set the variable in your shell before running `aws-ml-course lab run D2-L04-LAB --aws`.

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Prepare train/validation channels | `python src/prepare_data.py` | local |
| 2 | Run train.py locally with SageMaker environment variables (and one failing run) | `python src/run_local.py` | local |
| 3 | Package and inspect model.tar.gz | `python src/package_model.py` | local |
| 4 | Render the CreateTrainingJob request | `python src/render_request.py` | local |
| 5 | Run the same script as a SageMaker training job (ml.m5.large, managed Spot) | `python src/launch_sagemaker.py` | AWS, billable |

## Run it

```bash
aws-ml-course lab D2-L04-LAB                 # overview
aws-ml-course lab run D2-L04-LAB             # local steps
aws-ml-course lab run D2-L04-LAB --step 2    # one step
aws-ml-course lab validate D2-L04-LAB
aws-ml-course lab run D2-L04-LAB --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

SageMaker starts the container, downloads each channel to `/opt/ml/input/data/<channel>`, passes hyperparameters as arguments, and runs your entry point. Whatever you write to `/opt/ml/model` becomes `model.tar.gz` in `S3OutputPath`. Lines printed to stdout go to CloudWatch Logs, and `MetricDefinitions` regexes turn them into training metrics (also used by automatic model tuning). On failure, the text in `/opt/ml/output/failure` becomes the job's `FailureReason`. Spot jobs need `MaxWaitTimeInSeconds >= MaxRuntimeInSeconds` and should checkpoint to `/opt/ml/checkpoints`.

## Expected output

"validation:auc=0.6x" (and train:auc around 0.86 - note the gap) printed by train.py;; output/model/model.joblib and metrics.json written.
The failing run (learning rate -1) exits non-zero and writes output/failure.
output/model.tar.gz contains model.joblib and metrics.json at the archive root.

## Validation

`aws-ml-course lab validate D2-L04-LAB` runs `python validate.py`, which checks:

- both channels exist
- the metric line was parsed and validation AUC > 0.6
- the failing run exited non-zero and wrote a failure reason
- `model.joblib` sits at the root of `model.tar.gz`
- the request enables Spot with MaxWait >= MaxRuntime and has two channels

## Exercises

1. Add `--max-depth 3` and compare the train/validation AUC gap.
2. Change `TrainingInputMode` to `FastFile` in the request. When is that better?
3. Make `train.py` save a checkpoint every 50 iterations to `/opt/ml/checkpoints` (use `warm_start`).

## Troubleshooting

| Problem | Fix |
|---|---|
| Step 2 exits 1 | Read the printed traceback; the failing run is expected, the first run must succeed |
| Step 5 `Set MLA_SAGEMAKER_ROLE_ARN` | Export the role ARN in your shell |
| Step 5 `ResourceLimitExceeded` | Request a Spot training quota for ml.m5.large or remove `use_spot_instances` |
| Step 5 job waits a long time in `Starting` | Spot capacity; it gives up after `max_wait` |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D2-L04-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D2-L04-LAB         # local: python -m aws_ml_course.labkit clean
aws-ml-course lab cleanup D2-L04-LAB --aws   # AWS: deletes what the AWS steps created (type 'delete')
```

**Cost:** steps 1-4 free. Step 5: one ml.m5.large Spot job for a few minutes (well under $0.05) plus a few KB in S3.
