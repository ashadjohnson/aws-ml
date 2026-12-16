# D3-L01-LAB · Package a model for SageMaker hosting - inference handlers, model.tar.gz, local container contract

Accompanies lesson **D3-L01** (model packaging and containers). Steps 1-4 reproduce the SageMaker serving contract locally with the Python standard library. Step 5 optionally deploys to a real endpoint and deletes it in the same step.

## Objectives

- Train and save a scikit-learn preprocessing + model pipeline as one artifact
- Package model.tar.gz with code/inference.py and code/requirements.txt the way the SageMaker scikit-learn container expects
- Unit-test model_fn, input_fn, predict_fn and output_fn without any server
- Serve the model locally with /ping and /invocations and call it with CSV, JSON and a bad content type
- Optionally deploy to a real-time endpoint, invoke it, and delete it in the same step

## Prerequisites

- Lessons D3-L01 (and D2-L04 for the training contract)
- Optional AWS step: `uv pip install -e '.[sagemaker]'` and MLA_SAGEMAKER_ROLE_ARN

## Packages

`scikit-learn`, `pandas`, `joblib`, `sagemaker (optional)`

## AWS permissions (optional AWS steps only)

- sagemaker:CreateModel, CreateEndpointConfig, CreateEndpoint, DescribeEndpoint, DeleteEndpoint, DeleteEndpointConfig, DeleteModel
- sagemaker:InvokeEndpoint, iam:PassRole on the execution role
- s3:CreateBucket, s3:PutObject, s3:GetObject, s3:DeleteObject, s3:DeleteBucket

## Files

| File | Purpose |
|---|---|
| `src/inference.py` | `model_fn`, `input_fn`, `predict_fn`, `output_fn` for the SageMaker scikit-learn container |
| `src/requirements.txt` | Packages the container installs from `code/requirements.txt` |
| `src/train_save.py` | Step 1: one Pipeline (imputation, scaling, one-hot, logistic regression) -> `output/model/model.joblib` |
| `src/package.py` | Step 2: `output/model.tar.gz` with `code/` inside |
| `src/test_handlers.py` | Step 3: five unit tests (CSV, JSON records and lists, unseen categories and missing values, CSV output, 415 errors) |
| `src/serve.py` | Minimal `/ping` + `/invocations` server; run it yourself with `python src/serve.py --port 8080` |
| `src/serve_smoke.py` | Step 4: starts the server on a free port, calls it, stops it |
| `src/deploy_endpoint.py` | Step 5 (AWS): SDK `SKLearnModel.deploy`, one prediction, then delete endpoint, config and model |
| `src/cleanup_aws.py` | Removes anything left behind and the bucket |
| `validate.py` | Checks outputs |

## Configuration

Step 5 needs `MLA_SAGEMAKER_ROLE_ARN` and `uv pip install -e '.[sagemaker]'`.

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Train and save the churn pipeline | `python src/train_save.py` | local |
| 2 | Package model.tar.gz and inspect it | `python src/package.py` | local |
| 3 | Unit-test the inference handlers | `python src/test_handlers.py` | local |
| 4 | Start the local /ping + /invocations server and call it | `python src/serve_smoke.py` | local |
| 5 | Deploy a real-time endpoint (ml.m5.large), invoke it, delete it | `python src/deploy_endpoint.py` | AWS, billable |

## Run it

```bash
aws-ml-course lab D3-L01-LAB                 # overview
aws-ml-course lab run D3-L01-LAB             # local steps
aws-ml-course lab run D3-L01-LAB --step 2    # one step
aws-ml-course lab validate D3-L01-LAB
aws-ml-course lab run D3-L01-LAB --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

Saving preprocessing and model as one pipeline means the endpoint applies exactly the training transformations (no training-serving skew). The container calls `model_fn` once and the other three handlers per request; `/ping` must return 200 before SageMaker sends traffic, and `/invocations` errors surface to callers as `ModelError`. The local server shows the same behaviour: an unsupported content type returns HTTP 415 rather than a stack trace. Try it by hand: `python src/serve.py` in one terminal and `curl -s -X POST -H 'Content-Type: text/csv' --data-binary @output/sample.csv localhost:8080/invocations` in another.

## Expected output

model.tar.gz contains model.joblib, code/inference.py and code/requirements.txt.
All handler tests pass. GET /ping -> 200; POST /invocations with CSV and JSON -> probabilities;
an unsupported content type -> HTTP 415 with an error message.

## Validation

`aws-ml-course lab validate D3-L01-LAB` runs `python validate.py`, which checks:

- `model.tar.gz` contains `model.joblib`, `code/inference.py` and `code/requirements.txt`
- all handler tests pass
- `/ping` returns 200, CSV and JSON invocations succeed, a bad content type returns 415

## Exercises

1. Add support for `application/jsonlines` input in `input_fn` and a test for it.
2. Return both probability and predicted label in `output_fn`.
3. Time 1,000 requests against the local server. Which handler dominates latency?

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: output/model/model.joblib` | Run step 1 |
| Port already in use when running `serve.py` manually | Use `--port 8081` |
| Endpoint creation fails with a health-check error | Read `/aws/sagemaker/Endpoints/<name>` logs; usually an import error in `inference.py` or a missing package in `requirements.txt` |
| `Set MLA_SAGEMAKER_ROLE_ARN first` | Export your execution role ARN |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D3-L01-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D3-L01-LAB         # local: python -m aws_ml_course.labkit clean
aws-ml-course lab cleanup D3-L01-LAB --aws   # AWS: deletes what the AWS steps created (type 'delete')
```

**Cost:** steps 1-4 free. Step 5: an ml.m5.large endpoint for the few minutes it exists (~$0.12 per hour, usually a cent or two). The step deletes it; run the AWS cleanup if the step was interrupted.
