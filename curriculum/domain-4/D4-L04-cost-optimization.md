# D4-L04 · Cost Optimization and Rightsizing for ML Workloads

> **Domain 4 · Task 4.2 Monitor and optimize infrastructure and costs** · ~45 minutes · Related: `D3-L02-LAB`, Project P3
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

ML bills grow quietly: idle notebooks, endpoints left running after a demo,
over-sized GPU instances, full-price training that could use Spot, and
storage nobody cleans up. This lesson covers cost visibility (tags, Cost
Explorer, AWS Budgets, Cost and Usage Reports, Cost Anomaly Detection),
rightsizing with SageMaker Inference Recommender and AWS Compute Optimizer,
purchasing options (Savings Plans, Spot), architectural choices that cut
cost (serverless/async/batch, multi-model endpoints, autoscaling, scale to
zero), and storage lifecycle.

## 2. Learning objectives

1. Implement a tagging strategy and activate cost allocation tags.
2. Use Cost Explorer, Budgets, Cost Anomaly Detection and CUR to track ML
   spend by team, project and environment.
3. Rightsize endpoints with Inference Recommender load tests and choose
   instance families (CPU, GPU, Inferentia, Graviton).
4. Apply SageMaker Savings Plans, managed Spot training with checkpoints,
   and warm pools appropriately.
5. Reduce idle cost with lifecycle policies, auto-shutdown of idle apps,
   scale-to-zero and storage lifecycle rules.

## 3. Technical foundations

**Cost drivers in SageMaker AI.**

| Component | Billed by | Idle risk |
|---|---|---|
| Studio apps / notebooks | Instance-hour while running | High |
| Training / processing jobs | Instance-second while running | Low (ends with job) |
| Real-time endpoints | Instance-hour, always on | High |
| Serverless endpoints | Compute per ms + requests | None |
| Async endpoints | Instance-hour, can scale to zero | Low |
| Batch transform | Instance-second per job | None |
| Storage (S3, EBS volumes, ECR) | GB-month | Accumulates |
| Data transfer | Cross-AZ / internet egress / NAT gateway processing | Hidden |

**Purchasing options.**

- **SageMaker Savings Plans**: commit to $/hour for 1 or 3 years; discount
  applies to eligible SageMaker instance usage (training, inference,
  notebooks) across instance families and Regions.
- **Managed Spot training**: `use_spot_instances=True`, `max_wait ≥ max_run`,
  checkpoints to S3 so interrupted jobs resume. Savings are often large;
  the job reports billable vs training seconds.
- **On-demand**: flexibility, no commitment.

**Tools.** Cost Explorer (analyse/forecast), AWS Budgets (alerts and
actions at thresholds), Cost Anomaly Detection (ML-based unusual spend),
Cost and Usage Report / Data Exports (line-item data for Athena/QuickSight),
AWS Trusted Advisor and Compute Optimizer (rightsizing recommendations),
SageMaker Inference Recommender (load tests endpoint configurations).

## 4. Detailed explanations

### Tagging

Tag every resource with `Project`, `Environment`, `Owner`, `CostCenter`.
Activate them as **cost allocation tags** in the Billing console (tags only
appear in cost reports after activation and only for new usage). Enforce
tags with AWS Organizations **tag policies** and IAM conditions
(`aws:RequestTag`) so `CreateEndpoint` without tags is denied. SageMaker
propagates tags from the domain/user profile to apps, and pipeline/job
tags can be set per run.

### Rightsizing inference

1. Run **Inference Recommender** (default job: quick recommendations across
   instance types; advanced job: custom load test with your traffic pattern
   and latency/throughput requirements).
2. Compare cost per 1,000 inferences, p99 latency and max invocations.
3. Consider **AWS Inferentia** (`ml.inf2`) for high-throughput deep learning
   inference, **Graviton** (`ml.c7g`, `ml.m7g`) for cost-efficient CPU
   inference, GPUs (`ml.g5`, `ml.g6`) for large models.
4. Re-evaluate after model changes; monitor CPU/GPU utilisation – an
   endpoint at 8% CPU is oversized.

### Architectural savings

| Pattern | Saves when |
|---|---|
| Serverless inference | Intermittent traffic, tolerates cold starts |
| Async with scale to zero | Large/slow requests, bursty queues |
| Batch transform | No real-time need |
| Multi-model endpoints / inference components | Many low-traffic models |
| Autoscaling with scheduled minimums | Predictable daily cycles |
| Training: Spot + checkpoints, warm pools for iterative jobs | Long or repeated training |
| Smaller models (distillation, quantisation) [Advanced for C02] | Latency/cost-bound inference |
| S3 Intelligent-Tiering / lifecycle to Glacier | Old datasets and artifacts |
| VPC gateway endpoint for S3 | Avoid NAT gateway data processing charges |

### Idle resource hygiene

- Studio: idle shutdown settings for JupyterLab/Code Editor apps, or
  lifecycle configurations that stop idle kernels.
- Delete endpoints after experiments; the course's `lab cleanup` commands
  do this with confirmation.
- AWS Budgets **actions** can apply an IAM policy that denies new resource
  creation when a budget is exceeded.
- Expire `datacapture/`, debug outputs and old model artifacts with S3
  lifecycle rules.

## 5. AWS service architecture

All ML resources carry `Project`/`Environment`/`Owner` tags enforced by tag
policies. A monthly AWS Budget per project sends alerts at 80% forecast and
100% actual; an action applies a deny policy for non-production at 120%.
Cost Anomaly Detection monitors the SageMaker service. CUR data lands in
S3 and is queried with Athena; a QuickSight dashboard shows cost per 1,000
predictions per model. Inference Recommender runs after each major model
version, and Compute Optimizer/Trusted Advisor findings are reviewed
monthly.

## 6. Python implementation

Estimate monthly cost of hosting options (prices are parameters, not
hard-coded facts; take them from the AWS Pricing pages for your Region):

```python
HOURS = 730

def realtime_cost(price_per_hour, instances):
    return price_per_hour * instances * HOURS

def serverless_cost(requests, avg_ms, memory_gb, price_per_gb_s, price_per_m_requests=0.0):
    compute = requests * (avg_ms / 1000) * memory_gb * price_per_gb_s
    return compute + requests / 1e6 * price_per_m_requests

def spot_saving(on_demand_hourly, hours, spot_discount=0.7, interruptions_overhead=0.1):
    spot = on_demand_hourly * (1 - spot_discount) * hours * (1 + interruptions_overhead)
    return on_demand_hourly * hours - spot

# Example with placeholder prices
print(round(realtime_cost(0.115, 2)), round(serverless_cost(300_000, 120, 2, 0.00002)))
print(round(spot_saving(3.825, 40)))
```

Find endpoints with low utilisation:

```python
import boto3, datetime as dt
cw, sm = boto3.client("cloudwatch"), boto3.client("sagemaker")
for ep in sm.list_endpoints()["Endpoints"]:
    stats = cw.get_metric_statistics(Namespace="AWS/SageMaker", MetricName="Invocations",
        Dimensions=[{"Name": "EndpointName", "Value": ep["EndpointName"]},
                    {"Name": "VariantName", "Value": "AllTraffic"}],
        StartTime=dt.datetime.utcnow() - dt.timedelta(days=7), EndTime=dt.datetime.utcnow(),
        Period=86400, Statistics=["Sum"])
    total = sum(p["Sum"] for p in stats["Datapoints"])
    if total < 100:
        print("candidate for serverless/deletion:", ep["EndpointName"], int(total))
```

## 7. AWS CLI implementation

```bash
# Cost by service and tag for last month
aws ce get-cost-and-usage --time-period Start=2026-11-01,End=2026-12-01 --granularity MONTHLY \
  --metrics UnblendedCost --group-by Type=TAG,Key=Project \
  --filter '{"Dimensions":{"Key":"SERVICE","Values":["Amazon SageMaker"]}}'

# Budget with alert
aws budgets create-budget --account-id <acct> --budget file://budget.json \
  --notifications-with-subscribers file://notify.json

# Inference Recommender
aws sagemaker create-inference-recommendations-job --job-name churn-rec --job-type Default \
  --role-arn <role> --input-config ModelPackageVersionArn=<arn>
aws sagemaker describe-inference-recommendations-job --job-name churn-rec \
  --query 'InferenceRecommendations[].{t:EndpointConfiguration.InstanceType,c:Metrics.CostPerInference,l:Metrics.ModelLatency}'

# Spot training flags on create-training-job
#   --enable-managed-spot-training --stopping-condition MaxRuntimeInSeconds=3600,MaxWaitTimeInSeconds=7200
#   --checkpoint-config S3Uri=s3://<bucket>/checkpoints/
```

## 8. Architecture diagram

```mermaid
flowchart LR
  Res[ML resources with tags] --> CUR[(Cost and Usage data in S3)]
  CUR --> Ath[Athena] --> QS[QuickSight cost per 1k predictions]
  Res --> CE[Cost Explorer]
  CE --> Bud[AWS Budgets] --> Act[Alert / deny-create action]
  CE --> CAD[Cost Anomaly Detection] --> SNS[SNS]
  Model[New model version] --> IR[Inference Recommender] --> Pick[Right instance type]
```

## 9. Practical engineering scenario

Monthly SageMaker spend doubled. Cost Explorer grouped by the `Project` tag
shows 40% untagged. The engineer enforces tags with an IAM condition,
activates cost allocation tags, and finds: six demo endpoints with fewer
than 50 invocations per week (moved to serverless or deleted), a training
pipeline running on-demand `ml.p4d` for 30 hours a week (switched to Spot
with checkpointing), Studio apps never shut down (idle shutdown enabled),
and 12 TB of data capture in S3 Standard (lifecycle to Glacier after 30
days). Inference Recommender shows an `ml.c7g` instance meets latency at
lower cost than the current `ml.m5.2xlarge`. Spend returns below the
original level, and a Budget with anomaly detection prevents a repeat.

## 10. Hands-on lab

`aws-ml-course lab D3-L02-LAB` includes cost estimates for real-time,
serverless, async and batch options with configurable prices. Project P3
(`aws-ml-course project P3`) adds a multi-model endpoint cache simulation
and cost comparison. The course itself tags every AWS resource it creates
with `Project=mla-academy` and `ManagedBy=aws-ml-course`, and every lab has a
`cleanup` command.

## 11. Common mistakes

- Tagging resources but not activating cost allocation tags.
- Running real-time endpoints for workloads that are batch in nature.
- Spot training without checkpoints, losing progress on interruption.
- Buying Savings Plans before rightsizing.
- Forgetting NAT gateway and cross-AZ data transfer costs for training data.
- Leaving Studio apps and endpoints running after experiments.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Tags missing from Cost Explorer | Not activated, or usage before activation | Activate cost allocation tags; wait up to 24 h |
| Spot job takes very long | Capacity unavailable; `max_wait` large | Allow more instance types/Regions, reduce `max_wait`, fall back to on-demand |
| Spot job restarts from scratch | No checkpointing | Write checkpoints to `/opt/ml/checkpoints` and set `checkpoint_s3_uri` |
| Unexpected cost spike | New endpoint or job left running | Cost Anomaly Detection + CloudTrail `Create*` events |
| Inference Recommender job fails | Model package missing sample payload/framework info | Provide sample payload and domain/task metadata |

## 13. Certification examination questions

**Q1.** A training job takes 20 hours on GPU instances and can tolerate
interruptions. How can the team reduce cost with the LEAST impact on
results?

A. Use managed Spot training with checkpointing to S3
B. Use a smaller instance without changes
C. Use serverless inference
D. Use SageMaker Savings Plans for one week

<details><summary>Answer</summary>

**A.** Managed Spot plus checkpoints reduces cost substantially and resumes
after interruptions.
</details>

**Q2.** Finance needs ML costs broken down by project and environment. What
must the engineer do? (Choose TWO.)

A. Tag resources with `Project` and `Environment`
B. Activate the tags as cost allocation tags
C. Enable CloudTrail data events
D. Enable Model Monitor
E. Create a VPC endpoint

<details><summary>Answer</summary>

**A, B.** Tags must be applied and activated to appear in cost reports.
</details>

**Q3.** Which tool load tests a model on several instance types and reports
cost per inference and latency?

A. AWS Compute Optimizer
B. SageMaker Inference Recommender
C. AWS Budgets
D. SageMaker Clarify

<details><summary>Answer</summary>

**B.** Inference Recommender benchmarks endpoint configurations.
</details>

## 14. Knowledge assessment

1. Which SageMaker resources keep billing while idle?
2. What do `max_run` and `max_wait` control for Spot training?
3. Why can a VPC gateway endpoint for S3 reduce cost?

<details><summary>Model answers</summary>

1. Real-time endpoints, running Studio/notebook apps, provisioned
   concurrency, and storage; async endpoints unless scaled to zero.
2. `max_run`: maximum training time; `max_wait`: maximum total time
   including waiting for Spot capacity (must be ≥ `max_run`).
3. Traffic to S3 stays on the gateway endpoint instead of the NAT gateway,
   avoiding NAT data processing charges.
</details>

Interactive: `aws-ml-course quiz D4-L04`.

## 15. Key takeaways

- Visibility first: tags + activation, Cost Explorer, Budgets, anomaly detection, CUR.
- Rightsize with Inference Recommender and utilisation metrics before committing.
- Spot + checkpoints for training; Savings Plans for steady usage.
- Match inference option to traffic; scale to zero where possible.
- Clean up idle apps, endpoints and storage.

## 16. Official documentation and references

- SageMaker pricing: https://aws.amazon.com/sagemaker/pricing/
- Managed Spot training: https://docs.aws.amazon.com/sagemaker/latest/dg/model-managed-spot-training.html
- Inference Recommender: https://docs.aws.amazon.com/sagemaker/latest/dg/inference-recommender.html
- SageMaker Savings Plans: https://docs.aws.amazon.com/savingsplans/latest/userguide/what-is-savings-plans.html
- Cost allocation tags: https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/cost-alloc-tags.html
- AWS Budgets: https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html
- Cost Anomaly Detection: https://docs.aws.amazon.com/cost-management/latest/userguide/manage-ad.html
- Studio idle shutdown: https://docs.aws.amazon.com/sagemaker/latest/dg/studio-updated-idle-shutdown.html
