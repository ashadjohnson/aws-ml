# D3-L02 · SageMaker Inference Options: Real-time, Serverless, Asynchronous, and Batch Transform

> **Domain 3 · Task 3.1 Manage deployment infrastructure** · ~75 minutes · Lab: `D3-L02-LAB`
> Exam scope: MLA-C02 and MLA-C01. A top exam topic: match requirements to the inference option.

## 1. Lesson overview

SageMaker AI offers four core ways to serve predictions, each with different
latency, payload, duration, scaling and cost characteristics:
**real-time endpoints**, **serverless inference**, **asynchronous
inference**, and **Batch Transform**. Picking correctly is the single most
common Domain 3 question pattern. This lesson gives you the numbers, the
mechanics and a decision procedure, plus CPU vs GPU selection.

## 2. Learning objectives

1. State the payload, timeout and scaling characteristics of each option.
2. Choose an option from latency, traffic pattern, payload size and cost
   requirements.
3. Configure serverless memory/concurrency, async output/notifications and
   scale-to-zero, and Batch Transform splitting/joining.
4. Select instance families (CPU, GPU, AWS Inferentia) for inference.
5. Invoke each option correctly from boto3.

## 3. Technical foundations

| Option | Payload | Processing time | Scaling | Scale to zero | Billing | Best for |
|---|---|---|---|---|---|---|
| **Real-time endpoint** | < 6 MB | < 60 s per request | Auto scaling on instances | Via inference components (min copies 0) | Per instance-hour while running | Steady/interactive traffic, low latency (ms), GPUs |
| **Serverless inference** | ≤ 4 MB | < 60 s | Automatic (concurrency) | Yes (idle → no compute cost) | Per ms of compute + data processed | Intermittent/unpredictable traffic tolerant of cold starts; CPU only |
| **Asynchronous inference** | ≤ 1 GB (input in S3) | Up to 1 hour | Auto scaling, including to 0 instances | Yes | Per instance-hour while instances run | Large payloads, long processing, bursty queues (video, documents, LLM batches) |
| **Batch Transform** | ≤ 100 MB per record/mini-batch; whole datasets | Days for a job | Job-level instance count | N/A (job ends) | Per instance-hour for job duration | Offline scoring of entire datasets, no endpoint needed |

Latency budget intuition: real-time (milliseconds to ~1 s), serverless
(milliseconds warm; seconds on cold start), async (seconds to minutes, queue
based), batch (minutes to hours).

## 4. Detailed explanations

### Real-time endpoints

Persistent instances behind an HTTPS endpoint (`InvokeEndpoint`). One or more
**production variants** (A/B testing, D4-L02), auto scaling (D3-L04), data
capture for monitoring (D4-L01), multi-AZ placement when instance count ≥ 2
(recommended for production availability). Supports GPUs, multi-model and
multi-container endpoints (D3-L03), **inference components** to pack several
models with per-model resource allocation and scale-to-zero, and response
streaming for LLMs (`InvokeEndpointWithResponseStream`).

### Serverless inference

Configure `MemorySizeInMB` (1,024–6,144 MB in 1 GB steps; CPU scales with
memory) and `MaxConcurrency` (per endpoint). No instance selection, no GPUs.
**Cold starts** occur after idle periods or when scaling out; **provisioned
concurrency** keeps a number of instances warm (billed) for predictable
latency. Good for dev/test, internal tools, spiky low-volume APIs.

### Asynchronous inference

Client uploads input to S3 and calls `InvokeEndpointAsync` with
`InputLocation`; SageMaker queues the request, processes it, writes output to
`S3OutputPath`, and optionally publishes success/error notifications to
**Amazon SNS**. Auto scaling can scale **to zero** when the queue is empty
(scale on `ApproximateBacklogSizePerInstance`; add a step-scaling policy on
`HasBacklogWithoutCapacity` to scale out from zero). Ideal for large inputs
(images, audio, documents) and long inference (up to 1 hour).

### Batch Transform

A job that spins up instances, reads all objects under an S3 prefix, sends
records to the container (`SplitType=Line` to split files into records,
`BatchStrategy=MultiRecord` with `MaxPayloadInMB` to pack mini-batches),
writes `.out` files to S3, and terminates. `JoinSource=Input` appends
predictions to input records; `InputFilter`/`OutputFilter` (JSONPath) select
fields (e.g. drop the ID before inference but keep it in the output).
`MaxConcurrentTransforms` controls parallel requests per instance. No
persistent endpoint, so no idle cost. For scheduled batch scoring at scale.

### Instance selection

- **CPU** (`ml.c` compute-optimized, `ml.m` general, `ml.r` memory) for
  tree models, linear models, small NNs.
- **GPU** (`ml.g5`, `ml.g6`, `ml.p4d`, `ml.p5`) for large deep learning
  models/LLMs, high throughput batching.
- **AWS Inferentia** (`ml.inf2`) for cost-efficient deep learning inference
  (models compiled with the Neuron SDK).
- **Graviton** (`ml.c7g`, `ml.m7g`) for price-performance on CPU inference.
- Use **SageMaker Inference Recommender** to load-test instance types and
  pick the best cost/latency (D4-L04).

## 5. AWS service architecture

```
Real-time:   client ─InvokeEndpoint─► endpoint (variants, instances, autoscaling) ─► response (ms)
Serverless:  client ─InvokeEndpoint─► serverless endpoint (memory, max concurrency) ─► response (cold start possible)
Async:       client ─PutObject─► S3 input ─InvokeEndpointAsync(InputLocation)─► internal queue ─► instances (0..N)
                                                             └► S3 output ─► SNS success/error topic
Batch:       CreateTransformJob(S3 input prefix, split/join, instance count) ─► S3 output *.out ─► job ends
```

## 6. Python implementation

Deploy the same model four ways (SageMaker Python SDK):

```python
from sagemaker.serverless import ServerlessInferenceConfig
from sagemaker.async_inference import AsyncInferenceConfig

# 1) Real-time
rt = model.deploy(initial_instance_count=2, instance_type="ml.c6i.large", endpoint_name="churn-rt")

# 2) Serverless
sl = model.deploy(serverless_inference_config=ServerlessInferenceConfig(memory_size_in_mb=2048, max_concurrency=10),
                  endpoint_name="churn-serverless")

# 3) Asynchronous
asy = model.deploy(initial_instance_count=1, instance_type="ml.m5.large", endpoint_name="churn-async",
                   async_inference_config=AsyncInferenceConfig(
                       output_path=f"s3://{bucket}/async/output/",
                       notification_config={"SuccessTopic": success_arn, "ErrorTopic": error_arn}))

# 4) Batch Transform
transformer = model.transformer(instance_count=2, instance_type="ml.m5.large", strategy="MultiRecord",
                                assemble_with="Line", accept="text/csv", output_path=f"s3://{bucket}/batch/out/")
transformer.transform(f"s3://{bucket}/batch/in/", content_type="text/csv", split_type="Line",
                      input_filter="$[1:]", join_source="Input")   # drop ID column for inference, keep in output
```

Invoking with boto3:

```python
import boto3
smr = boto3.client("sagemaker-runtime")
r = smr.invoke_endpoint(EndpointName="churn-rt", ContentType="text/csv", Accept="application/json",
                        Body="12,39.0,20.5,1,standard,us-east,web")
print(r["Body"].read())
a = smr.invoke_endpoint_async(EndpointName="churn-async", ContentType="text/csv",
                              InputLocation=f"s3://{bucket}/async/input/batch-001.csv")
print(a["OutputLocation"])   # poll S3 or wait for SNS
```

The lab's `choose_inference.py` encodes the decision table below as a
function and tests it against 12 scenarios.

## 7. AWS CLI implementation

```bash
# Serverless endpoint configuration
aws sagemaker create-endpoint-config --endpoint-config-name churn-sl-cfg --production-variants \
  '[{"VariantName":"AllTraffic","ModelName":"churn-v3","ServerlessConfig":{"MemorySizeInMB":2048,"MaxConcurrency":10}}]'
aws sagemaker create-endpoint --endpoint-name churn-serverless --endpoint-config-name churn-sl-cfg
aws sagemaker wait endpoint-in-service --endpoint-name churn-serverless

# Batch transform job
aws sagemaker create-transform-job --transform-job-name churn-batch-2026-12 --model-name churn-v3 \
  --transform-input '{"DataSource":{"S3DataSource":{"S3DataType":"S3Prefix","S3Uri":"s3://<bucket>/batch/in/"}},"ContentType":"text/csv","SplitType":"Line"}' \
  --transform-output '{"S3OutputPath":"s3://<bucket>/batch/out/","AssembleWith":"Line"}' \
  --transform-resources InstanceType=ml.m5.large,InstanceCount=2 --batch-strategy MultiRecord

# ALWAYS delete endpoints you are not using
aws sagemaker delete-endpoint --endpoint-name churn-serverless
aws sagemaker delete-endpoint-config --endpoint-config-name churn-sl-cfg
```

## 8. Architecture diagram

```mermaid
flowchart TD
  R[Requirement] --> O{Need predictions for a whole dataset<br/>offline, no endpoint?}
  O -->|yes| BT[Batch Transform]
  O -->|no| L{Payload > 6 MB or processing > 60 s?}
  L -->|yes| AS[Asynchronous inference<br/>S3 in/out, SNS, scale to 0]
  L -->|no| T{Traffic intermittent and<br/>cold starts acceptable, CPU ok?}
  T -->|yes| SL[Serverless inference]
  T -->|no| RT[Real-time endpoint<br/>autoscaling, GPUs, multi-AZ]
```

## 9. Practical engineering scenario

A media company has three workloads for one image model: (1) a mobile app
needs a tag within 300 ms at 200 req/s all day; (2) a partner uploads 4K
videos (300 MB) for frame-level tagging, results needed within the hour; (3)
the entire 40-million-image archive must be re-tagged monthly.

**Design.** (1) **Real-time** GPU endpoint (ml.g5.xlarge × 2+ across AZs) with
target-tracking auto scaling. (2) **Asynchronous** endpoint with S3 input,
SNS completion notifications, scaling to zero between uploads. (3) **Batch
Transform** monthly with `SplitType`/`MultiRecord` and many instances; no
endpoint left running. A fourth internal tool used a few times a day →
**serverless** (if CPU suffices).

## 10. Hands-on lab

`aws-ml-course lab D3-L02-LAB`:

1. Encode the inference decision table and run it against scenarios.
2. Run a local "batch transform" over a CSV with split/filter/join semantics.
3. Simulate async inference with an S3-like inbox/outbox folder and a worker.
4. Estimate monthly cost for each option from a traffic profile.
5. *(Optional `--aws`)* deploy a serverless endpoint (no idle cost), invoke,
   then delete.

## 11. Common mistakes

- Real-time endpoint for a nightly scoring job (pays 24/7) — use Batch
  Transform.
- Serverless for GPU models or strict latency SLAs (cold starts).
- Real-time for 200-MB payloads (limit < 6 MB) — use async.
- Forgetting to delete endpoints after experiments.
- Single-instance production endpoints (no AZ redundancy).
- Batch Transform without `SplitType`, sending a huge file as one request.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `413`/payload too large on InvokeEndpoint | > 6 MB (real-time) or > 4 MB (serverless) | Async inference or compress/split |
| `ModelError` timeout after 60 s | Inference too slow | Async, larger/faster instance, optimise model |
| Serverless p99 latency spikes | Cold starts | Provisioned concurrency or real-time |
| Batch job fails "payload too large" | MultiRecord batch exceeds `MaxPayloadInMB` | Lower `MaxPayloadInMB`, use `SplitType=Line` |
| Async requests pile up, never processed | Scaled to 0, no scale-out policy from zero | Add `HasBacklogWithoutCapacity` step scaling |

## 13. Certification examination questions

**Q1.** Every night, 50 million records in S3 must be scored; results are
needed by morning. No real-time access is required. Which option is MOST
cost-effective?

A. Real-time endpoint with auto scaling
B. Serverless inference
C. SageMaker Batch Transform
D. Asynchronous inference with SNS

<details><summary>Answer</summary>

**C.** Batch Transform processes whole datasets and stops, avoiding idle
endpoint cost.
</details>

**Q2.** Users upload 500-MB audio files for transcription by a custom model;
processing takes up to 20 minutes, and traffic is sporadic. Which option?

A. Real-time endpoint
B. Serverless inference
C. Asynchronous inference with scale to zero
D. AWS Lambda

<details><summary>Answer</summary>

**C.** Async supports payloads up to 1 GB, processing up to 1 hour, and
scaling to zero. Real-time/serverless limits are 6 MB/4 MB and 60 s.
</details>

**Q3.** An internal app calls a small scikit-learn model a few hundred times
per day at unpredictable times. A few seconds of latency on the first call is
acceptable. Which option MINIMISES cost?

A. Real-time endpoint on ml.m5.large
B. Serverless inference
C. Batch Transform hourly
D. Multi-model endpoint on GPU

<details><summary>Answer</summary>

**B.** Serverless bills only for compute used and tolerates cold starts.
</details>

## 14. Knowledge assessment

1. State the payload limits for real-time, serverless, async and batch.
2. How does an async client learn that inference finished?
3. When would you choose Inferentia instances?

<details><summary>Model answers</summary>

1. Real-time < 6 MB; serverless ≤ 4 MB; async ≤ 1 GB; batch ≤ 100 MB per
   mini-batch (whole datasets per job).
2. SNS success/error notifications (or polling the S3 output location).
3. For high-volume deep learning inference where cost per inference matters
   and the model can be compiled with the Neuron SDK.
</details>

Interactive: `aws-ml-course quiz D3-L02`.

## 15. Key takeaways

- Real-time: low latency, persistent instances, GPUs, < 6 MB, < 60 s.
- Serverless: pay per use, cold starts, CPU only, ≤ 4 MB.
- Async: S3 payloads ≤ 1 GB, ≤ 1 hour, SNS, scale to zero.
- Batch Transform: whole datasets, no endpoint, split/filter/join.
- Delete idle endpoints; use Inference Recommender for instance choice.

## 16. Official documentation and references

- Inference options: https://docs.aws.amazon.com/sagemaker/latest/dg/deploy-model-options.html
- Feature matrix (limits): https://docs.aws.amazon.com/sagemaker/latest/dg/model-deploy-feature-matrix.html
- Serverless inference: https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html
- Asynchronous inference: https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference.html
- Async autoscaling to zero: https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference-autoscale.html
- Batch Transform: https://docs.aws.amazon.com/sagemaker/latest/dg/batch-transform.html
- Inference components: https://docs.aws.amazon.com/sagemaker/latest/dg/inference-components.html
