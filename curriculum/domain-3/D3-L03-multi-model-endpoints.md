# D3-L03 · Multi-model Endpoints, Multi-container Endpoints, and Deployment Targets

> **Domain 3 · Task 3.1** · ~45 minutes · Related: Project P3
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

Hosting one model per endpoint is simple but expensive when you have
hundreds or thousands of models (one per customer, region or product). AWS
provides **multi-model endpoints (MMEs)**, **multi-container endpoints
(MCEs)**, **inference components**, and alternative deployment targets —
**Amazon ECS**, **Amazon EKS**, **AWS Lambda**, and edge devices. This lesson
explains how each shares resources and when to use it.

## 2. Learning objectives

1. Explain how MMEs load models on demand from S3 and the trade-offs
   (cold loads, memory eviction).
2. Distinguish MMEs, MCEs (direct or serial invocation) and inference
   components.
3. Choose SageMaker vs ECS vs EKS vs Lambda as a deployment target.
4. Describe orchestrators for deployment workflows (SageMaker Pipelines,
   Apache Airflow / MWAA).
5. Estimate savings from consolidating models.

## 3. Technical foundations

**Utilisation.** Endpoint cost is driven by instance-hours. A model receiving
1 request per minute on its own ml.m5.large uses a tiny fraction of the
instance. Packing many models onto shared instances raises utilisation,
lowering cost per model — at the price of contention and loading latency.

## 4. Detailed explanations

### Multi-model endpoints (MME)

- One endpoint, one **container** type (same framework), many model artifacts
  under one S3 prefix (`s3://bucket/models/` containing `customer-001.tar.gz`, …).
- Request specifies `TargetModel="customer-001.tar.gz"`. If not loaded,
  SageMaker downloads it to the instance and loads it into memory (**cold
  load latency**); frequently used models stay cached; least-recently-used
  models are evicted under memory pressure.
- Add new models by copying artifacts to the prefix — no endpoint update.
- CPU and GPU (with Triton) supported. Metrics: `ModelLoadingWaitTime`,
  `ModelCacheHit`, `LoadedModelCount`.
- Best for **many similar models with infrequent, tolerant-of-occasional-cold-start access**
  (per-tenant models).

### Multi-container endpoints (MCE)

- Up to 15 **different** containers (different frameworks) on one endpoint.
- **Direct invocation:** call a specific container with
  `TargetContainerHostname`.
- **Serial invocation:** containers run as a pipeline (that's an inference
  pipeline).
- Best for a handful of heterogeneous models with steady traffic.

### Inference components

A newer real-time hosting model: an endpoint hosts multiple **inference
components**, each a model with its own CPU/GPU/memory reservation, copy
count and auto scaling policy — including scaling a component to zero
copies. Great for multiple FMs/LLMs on shared GPU instances.

### Other deployment targets

| Target | Choose when | Trade-offs |
|---|---|---|
| **SageMaker AI endpoints** | Managed ML hosting, autoscaling, monitoring, variants, guardrails | Least ops for ML; SageMaker pricing |
| **Amazon ECS (Fargate or EC2)** | Team already runs containers on ECS; model is part of a microservice | You build health checks, scaling, monitoring |
| **Amazon EKS** | Kubernetes standard; KServe/Ray/Triton; portability | Highest ops; powerful for platforms |
| **AWS Lambda** (container images up to 10 GB, ≤ 15 min, ≤ 10 GB memory, no GPU) | Tiny models, spiky low volume, event-driven | Cold starts, no GPU, package size limits |
| **Edge (IoT Greengrass)** | Offline/low-latency on devices | Device management, model compilation |
| **Amazon Bedrock** | Foundation models without hosting | Model choice limited to Bedrock catalog/imports |

### Orchestrators (skill 3.1)

**SageMaker Pipelines** (ML-native DAGs with lineage), **Amazon MWAA**
(managed Apache Airflow for broader data + ML workflows), **AWS Step
Functions** (serverless state machines with service integrations). Details in
D3-L06/L07.

## 5. AWS service architecture

```
MME: endpoint (1 container type) ◄─ InvokeEndpoint(TargetModel=tenant-17.tar.gz)
       instance memory cache ← lazy load from s3://…/models/tenant-*.tar.gz (LRU eviction)
MCE: endpoint (≤15 containers) ◄─ InvokeEndpoint(TargetContainerHostname=xgb | pytorch)
Inference components: endpoint ─ IC "llm-a" (2 GPUs, 1–4 copies) ─ IC "llm-b" (1 GPU, 0–2 copies)
```

## 6. Python implementation

Multi-model endpoint with the SDK:

```python
from sagemaker.multidatamodel import MultiDataModel

mme = MultiDataModel(name="tenant-churn-mme", model_data_prefix=f"s3://{bucket}/mme/models/",
                     model=template_sklearn_model)          # defines the shared container
predictor = mme.deploy(initial_instance_count=2, instance_type="ml.m5.xlarge", endpoint_name="tenant-churn")

mme.add_model(model_data_source=f"s3://{bucket}/models/tenant-017/model.tar.gz",
              model_data_path="tenant-017.tar.gz")         # copy into the prefix; no redeploy
print(list(mme.list_models()))

import boto3
boto3.client("sagemaker-runtime").invoke_endpoint(
    EndpointName="tenant-churn", TargetModel="tenant-017.tar.gz",
    ContentType="text/csv", Body="12,39.0,20.5,1,standard,us-east,web")
```

Cost comparison helper (used in Project P3):

```python
def monthly_cost(n_models, hourly_price, models_per_instance=None):
    instances = n_models if models_per_instance is None else -(-n_models // models_per_instance)
    return instances * hourly_price * 730

print(monthly_cost(300, 0.23))                         # one endpoint per model
print(monthly_cost(300, 0.23, models_per_instance=60)) # MME packing
```

## 7. AWS CLI implementation

```bash
# MME model container uses Mode=MultiModel and an S3 prefix
aws sagemaker create-model --model-name tenant-churn-mme \
  --execution-role-arn arn:aws:iam::<acct>:role/mla-academy-sagemaker \
  --primary-container Image=<sklearn-image>,ModelDataUrl=s3://<bucket>/mme/models/,Mode=MultiModel
aws s3 cp model.tar.gz s3://<bucket>/mme/models/tenant-018.tar.gz     # adds a model
aws sagemaker-runtime invoke-endpoint --endpoint-name tenant-churn --target-model tenant-018.tar.gz \
  --content-type text/csv --body '12,39.0,20.5,1,standard,us-east,web' --cli-binary-format raw-in-base64-out out.json
aws cloudwatch get-metric-statistics --namespace AWS/SageMaker --metric-name ModelCacheHit \
  --dimensions Name=EndpointName,Value=tenant-churn Name=VariantName,Value=AllTraffic \
  --start-time "$(date -u -d '-1 hour' +%FT%TZ)" --end-time "$(date -u +%FT%TZ)" --period 300 --statistics Average
```

## 8. Architecture diagram

```mermaid
flowchart LR
  C[Client: tenant 17] -->|TargetModel=tenant-17| MME[Multi-model endpoint]
  subgraph MME
    I1[Instance 1<br/>cache: t3, t17, t42]
    I2[Instance 2<br/>cache: t5, t9]
  end
  S3[(s3://…/mme/models/<br/>tenant-*.tar.gz)] -->|lazy load / evict LRU| I1
  S3 --> I2
```

## 9. Practical engineering scenario

A SaaS company trains a churn model per customer: 1,200 models, each
receiving 10–500 requests/day, all scikit-learn. One endpoint per model would
cost ~1,200 × $0.115 × 730 ≈ $100k/month. An MME on 4 × ml.m5.2xlarge
(~$1,350/month) handles the traffic; cold loads (~1–2 s) are acceptable for
the occasional rarely used tenant. Monitor `ModelCacheHit` and
`ModelLoadingWaitTime`; add instances if cache hit rate drops.

## 10. Hands-on lab

Project P3 (`aws-ml-course project P3`) includes `src/mme_simulation.py`,
simulating an LRU model cache with realistic request distributions to show
how cache hit rate and latency depend on memory per instance — then compares
costs of one-endpoint-per-model, MME and serverless.

## 11. Common mistakes

- MME with models of different frameworks (needs one container type — use MCE).
- MME for latency-critical models that can't tolerate cold loads.
- Lambda for models needing GPUs or > 10 GB images.
- Choosing EKS "for flexibility" when the team lacks Kubernetes operations
  skills and the requirement says "least operational overhead".

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| High latency for some tenants | Cold loads/evictions | More/larger instances, warm popular models |
| `ModelNotFound`/load error | Wrong `TargetModel` key or invalid tarball | Verify S3 key relative to prefix; test artifact |
| Instance OOM | Too many large models cached | Bigger memory instances; split into multiple MMEs |

## 13. Certification examination questions

**Q1.** A company hosts 800 XGBoost models (one per store) with low,
infrequent traffic. It wants to minimise hosting cost and add models without
redeploying. What should it use?

A. 800 real-time endpoints
B. A SageMaker multi-model endpoint
C. A multi-container endpoint
D. Batch Transform

<details><summary>Answer</summary>

**B.** MMEs share instances across many same-framework models loaded on
demand; new models are added by copying to the S3 prefix.
</details>

**Q2.** Three models built with PyTorch, TensorFlow and XGBoost must be served
from one endpoint, each invoked independently. What fits BEST?

A. Multi-model endpoint
B. Multi-container endpoint with direct invocation
C. Inference pipeline (serial)
D. Three Lambda functions

<details><summary>Answer</summary>

**B.** MCEs host different containers; direct invocation targets each
container. MME requires one container type; serial pipelines chain them.
</details>

**Q3.** A platform team already runs all microservices on Kubernetes and
wants model serving portable across clouds using KServe. Which target?

A. SageMaker serverless inference
B. Amazon EKS
C. AWS Lambda
D. SageMaker Batch Transform

<details><summary>Answer</summary>

**B.** EKS fits existing Kubernetes platforms and tools like KServe.
</details>

## 14. Knowledge assessment

1. What request parameter selects a model on an MME?
2. What causes MME cold-start latency?
3. When are inference components preferable to MMEs?

<details><summary>Model answers</summary>

1. `TargetModel` (the artifact key relative to the S3 prefix).
2. Downloading and loading a model not currently in the instance's memory
   cache (after first use or eviction).
3. When models need dedicated resource reservations, independent scaling
   (including to zero) and different containers — e.g. several LLMs on shared
   GPU instances.
</details>

Interactive: `aws-ml-course quiz D3-L03`.

## 15. Key takeaways

- MME: many same-framework models, lazy-loaded, cheap, cold loads.
- MCE: up to 15 different containers, direct or serial invocation.
- Inference components: per-model resources and scaling on shared endpoints.
- Targets: SageMaker (managed ML), ECS/EKS (container platforms), Lambda
  (tiny/spiky, no GPU), edge (Greengrass).

## 16. Official documentation and references

- Multi-model endpoints: https://docs.aws.amazon.com/sagemaker/latest/dg/multi-model-endpoints.html
- Multi-container endpoints: https://docs.aws.amazon.com/sagemaker/latest/dg/multi-container-endpoints.html
- Inference components: https://docs.aws.amazon.com/sagemaker/latest/dg/inference-components.html
- Lambda container images: https://docs.aws.amazon.com/lambda/latest/dg/images-create.html
- Amazon MWAA: https://docs.aws.amazon.com/mwaa/latest/userguide/what-is-mwaa.html
- Multi-model endpoint CloudWatch metrics (ModelCacheHit, ModelLoadingWaitTime): https://docs.aws.amazon.com/sagemaker/latest/dg/multi-model-endpoints-cloudwatch-metrics.html
- Production variants and A/B testing: https://docs.aws.amazon.com/sagemaker/latest/dg/model-ab-testing.html
