# D3-L04 · Endpoint Autoscaling and Compute Selection

> **Domain 3 · Task 3.2 Provision and configure resources** · ~60 minutes · Related: `D3-L02-LAB`, Project P3
> Exam scope: MLA-C02 and MLA-C01. GPU scaling for AI workloads is a C02 addition (skill 3.2.10).

## 1. Lesson overview

Endpoints must handle peak traffic without paying for peak capacity all day.
SageMaker endpoints scale with **Application Auto Scaling**: target
tracking, step scaling and scheduled scaling on CloudWatch metrics. This
lesson covers choosing the scaling metric, cooldowns, min/max capacity,
load-testing to find per-instance capacity, provisioned vs on-demand
resources, Spot for training, and GPU scaling for large models.

## 2. Learning objectives

1. Register an endpoint variant as a scalable target and attach a
   target-tracking policy on `SageMakerVariantInvocationsPerInstance`.
2. Choose scaling metrics (invocations, CPU/GPU utilisation, latency,
   concurrency, async backlog) and justify the choice.
3. Calculate a target value from load testing.
4. Use scheduled scaling for predictable peaks and step scaling for special
   cases (scale from zero).
5. Decide between on-demand and provisioned resources (serverless provisioned
   concurrency, Bedrock provisioned throughput) and use Spot where safe.

## 3. Technical foundations

**Target tracking** keeps a metric near a target value (like a thermostat):
Application Auto Scaling creates CloudWatch alarms and adds/removes
instances proportionally. **Step scaling** adds fixed steps when alarms
breach thresholds. **Scheduled scaling** changes min/max at set times.

**Choosing the target.** Load test one instance to find the maximum
sustainable requests per second (RPS) meeting your latency SLA, then:

```
target InvocationsPerInstance (per minute) = max_RPS × 60 × safety_factor   (safety ≈ 0.5)
```

Example: one instance handles 20 RPS within the SLA → 20 × 60 × 0.5 = 600
invocations per instance per minute.

**Cooldowns.** `ScaleOutCooldown` (short, e.g. 60 s) lets capacity grow
quickly; `ScaleInCooldown` (longer, e.g. 300–600 s) avoids flapping.
Instance start time for endpoints is minutes, so plan headroom.

## 4. Detailed explanations

### Scaling metrics

| Metric | Use when |
|---|---|
| `SageMakerVariantInvocationsPerInstance` (predefined) | Default for real-time; request count drives load |
| `CPUUtilization` / `GPUUtilization` / `GPUMemoryUtilization` (custom metric spec) | Request cost varies widely (payload size, generation length) |
| `ModelLatency`, `OverheadLatency` | SLA-driven step scaling/alarms |
| `ConcurrentRequestsPerModel` (high-resolution, inference components) | LLM/GenAI endpoints where requests are long-running |
| `ApproximateBacklogSizePerInstance` | Async inference queue depth |
| `HasBacklogWithoutCapacity` | Step policy to scale async endpoints out from zero |

For GenAI (skill 3.2.10), requests vary hugely in duration — scale on
concurrency or GPU utilisation rather than invocation count, size instances
to fit model weights + KV cache, and use inference components to pack and
scale models independently.

### Capacity and purchase options

- **On-demand endpoints:** pay per instance-hour. **Savings Plans
  (SageMaker)** reduce price for committed usage (D4-L04).
- **Serverless:** on-demand by default; **provisioned concurrency** for
  predictable latency.
- **Bedrock:** on-demand tokens vs **Provisioned Throughput** (model units,
  commitment) for guaranteed capacity and custom models.
- **Spot:** for training (managed Spot) and fault-tolerant batch processing,
  **not** for real-time endpoints.
- **Service quotas:** instance-type limits per account/Region can block
  scale-out — request increases proactively.

### Availability

Run ≥ 2 instances for production real-time endpoints: SageMaker spreads them
across Availability Zones. Set auto scaling `MinCapacity ≥ 2`.

## 5. AWS service architecture

```
CloudWatch metric (InvocationsPerInstance, per variant)
      ▲                                │ alarms (created by target tracking)
Endpoint variant ◄── Application Auto Scaling (scalable target: sagemaker:variant:DesiredInstanceCount,
                                               min 2, max 10, target-tracking 600, cooldowns)
                  ◄── Scheduled action: weekdays 08:00 min=6; 20:00 min=2
```

IAM: Application Auto Scaling uses the service-linked role
`AWSServiceRoleForApplicationAutoScaling_SageMakerEndpoint`; the caller needs
`application-autoscaling:*` on the resource and `sagemaker:UpdateEndpointWeightsAndCapacities`.

## 6. Python implementation

Register and attach a target-tracking policy (boto3):

```python
import boto3
aas = boto3.client("application-autoscaling")
resource_id = "endpoint/churn-rt/variant/AllTraffic"

aas.register_scalable_target(ServiceNamespace="sagemaker", ResourceId=resource_id,
                             ScalableDimension="sagemaker:variant:DesiredInstanceCount",
                             MinCapacity=2, MaxCapacity=10)
aas.put_scaling_policy(
    PolicyName="invocations-target", ServiceNamespace="sagemaker", ResourceId=resource_id,
    ScalableDimension="sagemaker:variant:DesiredInstanceCount", PolicyType="TargetTrackingScaling",
    TargetTrackingScalingPolicyConfiguration={
        "TargetValue": 600.0,
        "PredefinedMetricSpecification": {"PredefinedMetricType": "SageMakerVariantInvocationsPerInstance"},
        "ScaleOutCooldown": 60, "ScaleInCooldown": 300,
    },
)
aas.put_scheduled_action(ServiceNamespace="sagemaker", ScheduledActionName="weekday-peak",
                         ResourceId=resource_id, ScalableDimension="sagemaker:variant:DesiredInstanceCount",
                         Schedule="cron(0 8 ? * MON-FRI *)", ScalableTargetAction={"MinCapacity": 6})
```

Simulating target tracking (lab `src/autoscaling_sim.py`, simplified):

```python
import math
def simulate(rpm_series, target=600, min_cap=2, max_cap=10, startup_minutes=5):
    capacity, pending, history = min_cap, [], []
    for minute, rpm in enumerate(rpm_series):
        pending = [(t, n) for t, n in pending if t > minute] + []
        capacity += sum(n for t, n in pending if t == minute)
        desired = min(max_cap, max(min_cap, math.ceil(rpm / target)))
        if desired > capacity:
            pending.append((minute + startup_minutes, desired - capacity))
        history.append({"minute": minute, "rpm": rpm, "capacity": capacity,
                        "per_instance": rpm / capacity, "overloaded": rpm / capacity > target / 0.5})
    return history
```

The lab version also models scale-in cooldown and reports overload minutes —
showing why a 50% safety factor and short scale-out cooldown matter.

## 7. AWS CLI implementation

```bash
aws application-autoscaling register-scalable-target --service-namespace sagemaker \
  --resource-id endpoint/churn-rt/variant/AllTraffic \
  --scalable-dimension sagemaker:variant:DesiredInstanceCount --min-capacity 2 --max-capacity 10
aws application-autoscaling put-scaling-policy --policy-name invocations-target --service-namespace sagemaker \
  --resource-id endpoint/churn-rt/variant/AllTraffic --scalable-dimension sagemaker:variant:DesiredInstanceCount \
  --policy-type TargetTrackingScaling --target-tracking-scaling-policy-configuration \
  '{"TargetValue":600,"PredefinedMetricSpecification":{"PredefinedMetricType":"SageMakerVariantInvocationsPerInstance"},"ScaleOutCooldown":60,"ScaleInCooldown":300}'
aws application-autoscaling describe-scaling-activities --service-namespace sagemaker \
  --resource-id endpoint/churn-rt/variant/AllTraffic --max-items 5
```

## 8. Architecture diagram

```mermaid
flowchart LR
  TRAFFIC[Requests] --> EP[Endpoint variant<br/>N instances across AZs]
  EP --> CW[CloudWatch<br/>InvocationsPerInstance]
  CW --> AAS[Application Auto Scaling<br/>target 600, min 2, max 10]
  AAS -->|scale out 60s cooldown| EP
  AAS -->|scale in 300s cooldown| EP
  SCHED[Scheduled action<br/>weekday peak min=6] --> AAS
```

## 9. Practical engineering scenario

A recommendation endpoint has latency spikes every weekday at 09:00 when
traffic jumps 5× within two minutes. Target tracking reacts, but new
instances need ~6 minutes to become InService. **Fix:** a scheduled action
raising `MinCapacity` at 08:45 on weekdays, a lower target value (more
headroom), short scale-out cooldown, and a CloudWatch alarm on p99
`ModelLatency`. Service quotas for the instance type were raised to cover the
max capacity.

## 10. Hands-on lab

`D3-L02-LAB` step 4 includes `src/autoscaling_sim.py`: feed a synthetic daily
traffic curve, compare target values (300/600/900) and cooldowns, and read
the overload minutes and instance-hours (cost) report. Generated AWS CLI
commands for the chosen policy are written to `output/autoscaling_commands.sh`.

## 11. Common mistakes

- Target value set to the instance's *maximum* capacity (no headroom).
- Min capacity 1 for production (no AZ redundancy).
- Long scale-out cooldowns.
- Scaling LLM endpoints on invocation count when request durations vary.
- Expecting Spot for real-time endpoints.
- Forgetting service quotas for max capacity.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Endpoint never scales out | Policy not attached/wrong resource ID | Check `describe-scaling-policies`; resource ID format |
| Scaling activity fails `ResourceLimitExceeded` | Instance quota | Raise quota |
| Flapping in/out | Short scale-in cooldown, noisy metric | Longer scale-in cooldown, higher target headroom |
| Latency spikes before scale-out completes | Instance startup time | Scheduled scaling, predictive headroom |

## 13. Certification examination questions

**Q1.** Which predefined metric is MOST commonly used for target-tracking
auto scaling of a SageMaker real-time endpoint?

A. CPUUtilization of the client
B. SageMakerVariantInvocationsPerInstance
C. ModelSetupTime
D. DiskUtilization

<details><summary>Answer</summary>

**B.** It's the predefined metric for SageMaker variant target tracking.
</details>

**Q2.** Traffic predictably triples every Monday morning and target tracking
reacts too slowly. What should the engineer add?

A. A longer scale-out cooldown
B. Scheduled scaling to raise minimum capacity before the peak
C. Spot instances for the endpoint
D. Reduce MaxCapacity

<details><summary>Answer</summary>

**B.** Scheduled actions pre-provision capacity for predictable peaks.
</details>

**Q3.** An LLM endpoint's requests vary from 1 to 40 seconds. Invocation-count
scaling leaves GPUs saturated. Which metric is MORE appropriate?

A. InvocationsPerInstance
B. Concurrent requests per model/copy or GPU utilization
C. Number of S3 objects
D. Endpoint creation time

<details><summary>Answer</summary>

**B.** Concurrency/GPU utilisation reflect actual load for long, variable
requests.
</details>

## 14. Knowledge assessment

1. Compute the target value if one instance handles 15 RPS within SLA (50%
   safety).
2. Why should scale-in be slower than scale-out?
3. How do you scale an async endpoint out from zero?

<details><summary>Model answers</summary>

1. 15 × 60 × 0.5 = 450 invocations per instance per minute.
2. Removing capacity too quickly risks overload if traffic rebounds; adding
   capacity quickly protects latency. Asymmetric cooldowns prevent flapping.
3. A step-scaling policy on the `HasBacklogWithoutCapacity` metric (plus
   target tracking on backlog per instance).
</details>

Interactive: `aws-ml-course quiz D3-L04`.

## 15. Key takeaways

- Target tracking on InvocationsPerInstance with a load-tested, headroom
  target; min ≥ 2 for production.
- Scheduled scaling for predictable peaks; step scaling for special signals.
- GenAI: scale on concurrency/GPU metrics; inference components.
- Spot for training/batch, not real-time endpoints; mind quotas.

## 16. Official documentation and references

- Endpoint auto scaling: https://docs.aws.amazon.com/sagemaker/latest/dg/endpoint-auto-scaling.html
- Auto scaling policy prerequisites/metrics: https://docs.aws.amazon.com/sagemaker/latest/dg/endpoint-auto-scaling-prerequisites.html
- Load testing for scaling: https://docs.aws.amazon.com/sagemaker/latest/dg/endpoint-scaling-loadtest.html
- Application Auto Scaling target tracking: https://docs.aws.amazon.com/autoscaling/application/userguide/application-auto-scaling-target-tracking.html
- Serverless provisioned concurrency: https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints-provisioned.html
- Bedrock Provisioned Throughput: https://docs.aws.amazon.com/bedrock/latest/userguide/prov-throughput.html
