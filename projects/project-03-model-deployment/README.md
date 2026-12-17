# P3 · Model Deployment - package, contract-test, load-test, choose the inference option, scale and roll out safely

Capstone 3 takes Capstone 2's fraud model from a joblib file to something you could put in front of card authorisations. You package it the way SageMaker expects, pin down the serving contract with tests before anything is deployed, measure latency and throughput on a local stand-in for the inference container, and use those numbers to choose an inference option and an auto scaling policy. Two simulations cover the decisions that are expensive to learn in production: when a multi-model endpoint pays off, and how canary or linear traffic shifting with alarm-based rollback limits the damage of a bad release. The [Advanced] step deploys a real endpoint with data capture (which Capstone 5's Model Monitor reads) and tears it down after a smoke test.

## Architecture

```mermaid
flowchart LR
  P2[(P2 model.joblib\n+ threshold)] --> PKG[model.tar.gz\nmodel + config + code/inference.py]
  PKG --> CT[Contract tests\n200 / 400 / 415]
  PKG --> SRV[Local container\n/ping, /invocations]
  SRV --> LT[Load test\np50 / p99 / rps, batching]
  LT --> CH{Choose option}
  CH --> RT[Real-time\n+ auto scaling]
  CH --> SL[Serverless]
  CH --> AS[Async]
  CH --> BT[Batch transform]
  CH --> MME[Multi-model endpoint\nLRU simulation]
  RT --> RO[Blue/green rollout\ncanary, linear, auto-rollback]
  PKG -.-> AWS[SageMaker endpoint\ndata capture -> S3]
  AWS -.-> P5[(P5 Model Monitor)]
```

## Objectives

- Package a model as model.tar.gz with SageMaker inference handlers (model_fn, input_fn, predict_fn, output_fn)
- Test the serving contract before deploying - content types, 400 vs 415 errors, payload limits, the decision threshold
- Serve /ping and /invocations locally and load-test latency percentiles, throughput and batching
- Choose between real-time, serverless, asynchronous inference and batch transform from traffic and cost
- Write a target-tracking and scheduled auto scaling policy from measured throughput
- Explain when a multi-model endpoint pays off (LRU cache hit ratio vs traffic skew)
- Roll out a new version with blue/green canary or linear shifting and alarm-based auto-rollback
- [Advanced] Deploy to a real endpoint with data capture and auto scaling, smoke-test it and tear it down

## Prerequisites

- Domain 3 lessons D3-L01 to D3-L05 and labs D3-L01-LAB, D3-L02-LAB
- Capstone P2 (optional; P3 rebuilds P2's model if it is missing)
- Optional AWS step: uv sync --extra sagemaker, MLA_SAGEMAKER_ROLE_ARN, MLA_BUCKET

## Packages

`scikit-learn`, `pandas`, `numpy`, `joblib`, `sagemaker and boto3 (optional AWS step)`

## AWS permissions (optional AWS steps only)

- sagemaker:CreateTrainingJob, CreateModel, CreateEndpointConfig, CreateEndpoint, InvokeEndpoint, Delete* on mla-academy-p3-*
- application-autoscaling:RegisterScalableTarget, PutScalingPolicy, DeregisterScalableTarget
- s3:PutObject, GetObject, ListBucket, DeleteObject on MLA_BUCKET/p3/; iam:PassRole on the SageMaker execution role

## Files

| File | Purpose |
|---|---|
| `src/common.py` | Feature list, paths, approximate prices (us-east-1, check the pricing page) |
| `src/inference.py` | model_fn / input_fn / predict_fn / output_fn with 400 and 415 errors, a row limit and the threshold decision; Python 3.8 compatible |
| `src/package_model.py` | Copies P2's model (or rebuilds P2) and writes output/model.tar.gz in the SageMaker layout |
| `src/contract_test.py` | 12 requests covering CSV, JSON records and instances, charset, wrong types, bad columns, non-numeric, empty and oversized bodies |
| `src/serve_local.py` | ThreadingHTTPServer exposing /ping and /invocations through the same handlers |
| `src/load_test.py` | Concurrency sweep (1, 4, 8, 16) and batch-size sweep (1 to 500 rows); writes load_test.json |
| `src/choose_deployment.py` | Monthly cost of each inference option for four traffic patterns, the rules that rule options out, and autoscaling.json |
| `src/mme_simulation.py` | LRU cache over 300 models with Zipf traffic: hit ratio, evictions, latency and cost against 300 single endpoints |
| `src/rollout_simulation.py` | All-at-once vs canary 10% vs linear 25% for a good and a bad release, with a 5XX alarm that rolls back; DeploymentConfig JSON |
| `src/deploy_aws.py` | [AWS, billable] Trains in the sklearn 1.2 container, deploys with data capture and auto scaling, smoke-tests, deletes the endpoint unless --keep |
| `src/destroy_aws.py` | Deletes the endpoint, config, model, scaling target and everything under MLA_BUCKET/p3/ (asks you to type 'delete') |
| `validate.py` | 20 checks: archive layout, handler contract, local container, load test, decisions, scaling policy, MME, rollout |

## Configuration

Prices are in `PRICE` in src/common.py. Sizing assumptions (`WORKERS_PER_INSTANCE`, `TARGET_UTILISATION`, serverless memory and duration) are at the top of src/choose_deployment.py. The traffic scenarios are `SCENARIOS` in the same file. The AWS step needs `uv sync --extra sagemaker`, `MLA_SAGEMAKER_ROLE_ARN` and `MLA_BUCKET`, and refuses to deploy a model version that is not Approved unless you pass `--allow-pending`.

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Package Capstone 2's model as model.tar.gz (artifact + config + code/inference.py) | `python src/package_model.py` | local |
| 2 | Contract tests - 12 requests that must return 200, 400 or 415 | `python src/contract_test.py` | local |
| 3 | Local /ping + /invocations server under load - p50/p99, throughput, batching | `python src/load_test.py` | local |
| 4 | Choose an inference option for four traffic patterns; write the auto scaling policy | `python src/choose_deployment.py` | local |
| 5 | Multi-model endpoint simulation - LRU cache over 300 models with Zipf traffic | `python src/mme_simulation.py` | local |
| 6 | Blue/green rollout simulation - all at once vs canary vs linear with auto-rollback | `python src/rollout_simulation.py` | local |
| 7 | [Advanced] Real-time endpoint with data capture and auto scaling; smoke test; automatic teardown | `python src/deploy_aws.py --allow-pending` | AWS, billable |

## Run it

```bash
aws-ml-course project P3                 # overview
aws-ml-course project run P3             # local steps
aws-ml-course project run P3 --step 2    # one step
aws-ml-course project validate P3
aws-ml-course project run P3 --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

1. **Package.** SageMaker extracts model.tar.gz into /opt/ml/model; your handlers go in code/. The threshold travels with the model (inference_config.json) or as the FRAUD_THRESHOLD environment variable, so changing it is a new Model, not a retrain.
2. **Contract first.** A wrong content type is the client's problem with the format (415); a malformed body is a bad request (400). Neither should become a 500 that wakes someone up. The row limit points bulk callers at batch transform.
3. **Measure.** One Python process is GIL-bound: throughput stops at concurrency 1 and extra clients only add queueing latency. SageMaker's model server runs a worker per vCPU. Batching 500 rows per request costs the same per request and multiplies rows per second, which is why batch transform is cheap.
4. **Choose.** Steady traffic with a tight p99 wants provisioned real-time instances. Sporadic traffic that tolerates a cold start wants serverless. Large payloads or long processing want async, which queues and scales to zero. A monthly rescoring wants batch transform. The table shows the money; the ruled-out lines show the constraints that decide before money does.
5. **Scale.** InvocationsPerInstance is per minute, so the target is sustainable req/s x headroom x 60. Scale out fast, scale in slowly, and use a scheduled floor for peaks you know about.
6. **Many models.** An MME is two instances instead of three hundred, but every cache miss is a cold load from S3 that sets the p99. It works when traffic is skewed and models are similar in size and framework.
7. **Release.** With blue/green, the old fleet stays up during the bake, so rollback is a traffic switch. A canary limits a bad release to 10% of traffic until the alarm fires.

## Expected output

model.tar.gz ~80 KB: model.joblib, inference_config.json, code/inference.py.
Contract: 12/12 cases pass; is_fraud always equals score >= threshold (~0.68).
Load test: ~4 ms p50 single-row on one process; throughput flat with concurrency (one process, GIL); 500-row batches ~40,000+ rows/s.
Decisions: real-time / serverless / batch transform / async for the four patterns; target ~14,000 invocations per instance per minute.
MME: a 60-model cache serves ~78% of highly skewed traffic warm vs ~20% uniform; one MME ~130x cheaper than 300 endpoints.
Rollout: the bad release is rolled back in 2 minutes under every strategy; canary exposes ~10x fewer failed requests.

## Validation

`aws-ml-course project validate P3` runs `python validate.py`, which checks:

- model.tar.gz layout (artifact and config at the root, handlers in code/) and Python 3.8-compatible handlers
- all contract cases return the expected 200, 400 or 415, and is_fraud always equals score >= threshold
- a live local server answers /ping with 200 and a wrong content type with 415 (the validator starts it on a free port)
- the load test recorded percentiles and throughput, and batching multiplies rows per second
- each traffic pattern got the right inference option, and the scaling policy tracks InvocationsPerInstance with slow scale-in and a scheduled floor
- the MME hit ratio rises with cache size and traffic skew
- alarms roll back the bad release under every strategy, the good release completes, and the canary exposes far fewer failures

## Exercises

1. Change the bad release to a latency regression (p99 doubles, no errors). Which alarm would catch it, and what would you set as its threshold?
2. Rerun the load test with `OMP_NUM_THREADS=4`. Why does single-request latency barely move while concurrent throughput gets worse?
3. Raise `merchant onboarding` to 40 million requests a month. At what volume does real-time become cheaper than serverless?
4. Add a `shadow` strategy to rollout_simulation.py: 100% of traffic copied to green, 0 customer-facing failures, and the same detection time.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Capstone 2 model not found` | package_model.py runs P2's local steps for you. If that fails, run `aws-ml-course project run P2` first. |
| Load test numbers differ a lot from the README | They depend on your CPU. The validator checks relationships (batching beats single rows), not absolute numbers. |
| Port 8080 in use for serve_local.py | Pass `--port 8081`. The tests use a random free port. |
| `ModuleNotFoundError: sklearn` or unpickling errors on the endpoint | The AWS step trains inside the 1.2 container for exactly this reason. Do not upload output/model.tar.gz to the 1.2 container: it was pickled by your local scikit-learn. |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course project run P3 --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course project cleanup P3         # local: python -m aws_ml_course.labkit clean
aws-ml-course project cleanup P3 --aws   # AWS: deletes what the AWS steps created (type 'delete')
```

**Cost:** Steps 1 to 6 are free and local. Step 7 runs one training job (about $0.01) and an ml.m5.large endpoint for about 10 minutes (about $0.02), then deletes the endpoint. With `--keep`, the endpoint bills about $0.115 an hour until you run `python src/destroy_aws.py`. Captured requests and artefacts under MLA_BUCKET/p3/ cost fractions of a cent until destroy_aws.py removes them.
