# D3-L02-LAB · Choose and simulate inference options - real-time, serverless, async, batch, cost and autoscaling

Accompanies lessons **D3-L02** (inference options) and **D3-L04** (autoscaling). Steps 1-4 simulate every SageMaker hosting option locally. Step 5 optionally deploys a serverless endpoint, which has no idle cost, and deletes it in the same step.

## Objectives

- Encode the SageMaker inference decision table as a tested function
- Run a local batch transform with SplitType=Line, mini-batches, InputFilter, JoinSource and OutputFilter semantics
- Simulate asynchronous inference with an S3-like inbox/outbox, success/error notifications and a backlog metric
- Estimate monthly cost for each hosting option from a traffic profile and simulate target-tracking autoscaling
- Optionally deploy a serverless endpoint (no idle cost), invoke it, and delete it

## Prerequisites

- Lessons D3-L02 and D3-L04
- Optional AWS step: `uv pip install -e '.[sagemaker]'` and MLA_SAGEMAKER_ROLE_ARN

## Packages

`scikit-learn`, `pandas`, `numpy`, `sagemaker (optional)`

## AWS permissions (optional AWS steps only)

- sagemaker:CreateModel, CreateEndpointConfig, CreateEndpoint, DescribeEndpoint, InvokeEndpoint, Delete* (endpoint, config, model)
- iam:PassRole, s3:CreateBucket/PutObject/GetObject/DeleteObject/DeleteBucket

## Files

| File | Purpose |
|---|---|
| `src/choose_inference.py` | Step 1: decision function (payload, latency, processing time, GPU, cold-start tolerance) tested on 12 scenarios |
| `src/model_utils.py` | Trains or loads the small numeric churn model used by the simulations |
| `src/batch_transform.py` | Step 2: SplitType=Line, MultiRecord mini-batches, InputFilter, JoinSource=Input, OutputFilter -> `output/batch/output/*.out` |
| `src/async_sim.py` | Step 3: inbox/outbox queue, success/error notifications in `output/notifications/`, scale from and to zero |
| `src/cost_estimates.py` | Step 4a: monthly cost per option from a traffic profile (prices are command-line inputs) |
| `src/autoscaling_sim.py` | Step 4b: target tracking with targets 300/600/900 and two cooldown settings; writes `output/autoscaling_commands.sh` |
| `src/inference.py` | Handlers for the serverless step |
| `src/deploy_serverless.py` | Step 5 (AWS): serverless endpoint, a cold and a warm call, then delete |
| `src/cleanup_aws.py` | Removes leftovers and the bucket |
| `validate.py` | Checks outputs |

## Configuration

Step 5 needs `MLA_SAGEMAKER_ROLE_ARN` and `uv pip install -e '.[sagemaker]'`. Prices in `cost_estimates.py` are placeholders: pass current values from the SageMaker pricing page, for example `python src/cost_estimates.py --instance-hourly 0.115 --requests-per-day 50000`.

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Inference decision function and 12 scenarios | `python src/choose_inference.py` | local |
| 2 | Local batch transform (split, filter, join) | `python src/batch_transform.py` | local |
| 3 | Async inference simulation (inbox/outbox/notifications) | `python src/async_sim.py` | local |
| 4 | Monthly cost estimates and autoscaling simulation | `python src/cost_estimates.py && python src/autoscaling_sim.py` | local |
| 5 | Deploy a serverless endpoint, invoke it, delete it | `python src/deploy_serverless.py` | AWS, billable |

## Run it

```bash
aws-ml-course lab D3-L02-LAB                 # overview
aws-ml-course lab run D3-L02-LAB             # local steps
aws-ml-course lab run D3-L02-LAB --step 2    # one step
aws-ml-course lab validate D3-L02-LAB
aws-ml-course lab run D3-L02-LAB --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

Hard limits drive most decisions: real-time payloads under 6 MB with responses within 60 seconds, serverless up to 4 MB and 60 seconds with no GPUs, asynchronous up to 1 GB and one hour, and batch transform for whole datasets with no endpoint. The async simulation shows the scaling pattern from the lesson: a step-scaling policy on `HasBacklogWithoutCapacity` starts the first instance, target tracking on backlog per instance adds more, and the endpoint returns to zero when idle. The autoscaling simulation shows the trade-off between overload minutes (latency risk) and instance-hours (cost); the generated script contains `register-scalable-target` and `put-scaling-policy` commands for the chosen setting. Review it before running it against a real endpoint.

## Expected output

12/12 scenarios choose the expected option.
Batch output keeps the record id (JoinSource=Input + OutputFilter) though the model never saw it (InputFilter).
Async: oversized/corrupt requests produce error notifications; the backlog drains to zero.
Autoscaling: target 300 has the fewest overload minutes but the most instance-hours.

## Validation

`aws-ml-course lab validate D3-L02-LAB` runs `python validate.py`, which checks:

- all 12 decision scenarios pass
- batch output has one `.out` per input file, joined and filtered to `[id, prediction]`
- async produced 10 successes and 2 error notifications and scaled out from zero
- cost estimates exist
- a lower target costs more instance-hours and causes no more overload minutes; CLI commands were generated

## Exercises

1. Add a scenario: 'video frames, 2 GB per request'. What should `choose()` return, and why?
2. Change `MAX_PAYLOAD_BYTES` in the batch script to 2 KB and count mini-batches.
3. Add scheduled scaling (minimum 6 instances from 11:00 to 15:00) to the autoscaling simulation and compare overload minutes.

## Troubleshooting

| Problem | Fix |
|---|---|
| Step 2 `FileNotFoundError` | Run from the lab directory; the CLI does this |
| Serverless deploy fails on memory | Use 1024-6144 MB in 1 GB steps |
| First serverless call is slow | Expected: cold start. Provisioned concurrency removes it at extra cost |
| `Set MLA_SAGEMAKER_ROLE_ARN first` | Export your execution role ARN |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D3-L02-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D3-L02-LAB         # local: python -m aws_ml_course.labkit clean
aws-ml-course lab cleanup D3-L02-LAB --aws   # AWS: deletes what the AWS steps created (type 'delete')
```

**Cost:** steps 1-4 free. Step 5: serverless inference bills per request and compute time, so two calls cost a tiny fraction of a cent; the endpoint is deleted at the end of the step.
