"""Pick an inference option for four traffic patterns from measured throughput and approximate prices, then write
the auto scaling configuration for the real-time endpoint.

Options compared (MLA-C02 task 3.1): real-time endpoint, serverless inference, asynchronous inference, batch transform.
Prices are approximate us-east-1 on-demand figures in common.PRICE - check the pricing page before deciding."""
import json
import math

from common import HOURS_PER_MONTH, PRICE

from aws_ml_course.labkit import out, read_json, table, write_json

WORKERS_PER_INSTANCE = 2        # ml.m5.large has 2 vCPUs -> 2 model-server workers
TARGET_UTILISATION = 0.5        # leave headroom for spikes and instance replacement
SERVERLESS_MEMORY_GB = 2
SERVERLESS_MS_PER_REQUEST = 40  # billed duration per request including (de)serialisation, rounded up
PAYLOAD_KB = 1.0

SCENARIOS = [
    {"name": "card authorisation", "pattern": "steady 24x7, 150 req/s, p99 < 100 ms",
     "requests_per_month": 150 * 3600 * 24 * 30, "peak_rps": 300, "needs_sync": True, "latency_ms": 100},
    {"name": "merchant onboarding", "pattern": "sporadic, 20k requests/month, idle most of the day, seconds OK",
     "requests_per_month": 20_000, "peak_rps": 5, "needs_sync": True, "latency_ms": 2000},
    {"name": "monthly portfolio rescoring", "pattern": "50M rows once a month, nobody waiting",
     "requests_per_month": 0, "batch_rows": 50_000_000, "peak_rps": 0, "needs_sync": False, "latency_ms": None},
    {"name": "chargeback investigation", "pattern": "300 large payloads/day (up to 500 MB), minutes OK, bursts",
     "requests_per_month": 9_000, "peak_rps": 1, "needs_sync": False, "latency_ms": None, "large_payload": True},
]


def excluded(s: dict) -> list[str]:
    reasons = []
    if s["requests_per_month"] and (s.get("large_payload") or s["peak_rps"] > 200):
        reasons.append("serverless (payload > 4 MB or peak above 200 concurrent requests)")
    if s["requests_per_month"] and s["needs_sync"]:
        reasons.append("async (caller needs the answer in the response)")
    if s["requests_per_month"]:
        reasons.append("batch transform (requests arrive one by one and someone is waiting)")
    return reasons


def costs(s: dict, rps_per_instance: float, rows_per_s_batch: float) -> dict:
    inst_hour = PRICE["ml.m5.large_hour"]
    c = {}
    if s["requests_per_month"]:
        avg_rps = s["requests_per_month"] / (30 * 24 * 3600)
        instances = max(1, math.ceil(avg_rps / (rps_per_instance * TARGET_UTILISATION)))
        c["real-time"] = instances * inst_hour * HOURS_PER_MONTH
        gb_s = s["requests_per_month"] * SERVERLESS_MS_PER_REQUEST / 1000 * SERVERLESS_MEMORY_GB
        gb_data = s["requests_per_month"] * PAYLOAD_KB * 2 / 1024 / 1024
        if not s.get("large_payload") and s["peak_rps"] <= 200:   # serverless: 4 MB payload, max concurrency 200
            c["serverless"] = gb_s * PRICE["serverless_gb_second"] + gb_data * PRICE["serverless_gb_processed"]
        busy_hours = s["requests_per_month"] / (rps_per_instance * TARGET_UTILISATION) / 3600
        if not s["needs_sync"]:                       # async returns results later via S3 + SNS, not in the response
            c["async (scale to 0)"] = max(busy_hours, 1) * inst_hour + (0.25 * 30 * inst_hour if s.get("large_payload") else 0)
    if s.get("batch_rows"):
        hours = s["batch_rows"] / rows_per_s_batch / 3600
        c["batch transform"] = max(hours, 0.1) * inst_hour * 2       # 2 instances, billed while the job runs
        c["real-time"] = inst_hour * HOURS_PER_MONTH                 # an always-on endpoint used once a month
    return {k: round(v, 2) for k, v in c.items()}


def pick(s: dict, c: dict) -> tuple[str, str]:
    if s.get("batch_rows"):
        return "batch transform", "offline bulk scoring: no endpoint to keep running, pay only while the job runs"
    if s.get("large_payload"):
        return "async (scale to 0)", "payloads up to 1 GB and minutes of processing; queue absorbs bursts; scales to zero"
    if s["latency_ms"] and s["latency_ms"] < 500 and s["requests_per_month"] > 10_000_000:
        return "real-time", "steady high volume with a tight p99: provisioned instances are cheapest per request and have no cold start"
    cheapest = min(c, key=c.get)
    return cheapest, "low, idle-heavy traffic where cold starts are acceptable: pay per request, nothing when idle"


def main():
    lt = read_json(out("load_test.json"))
    rps_per_instance = lt["sustainable_rps_p99_100ms"] * WORKERS_PER_INSTANCE
    rows_per_s_batch = max(b["rows_per_s"] for b in lt["batching"]) * WORKERS_PER_INSTANCE
    print(f"measured: {lt['sustainable_rps_p99_100ms']} req/s per worker -> ~{rps_per_instance:.0f} req/s per ml.m5.large "
          f"({WORKERS_PER_INSTANCE} workers); batch ~{rows_per_s_batch:,.0f} rows/s per instance\n")
    decisions = []
    for s in SCENARIOS:
        c = costs(s, rps_per_instance, rows_per_s_batch)
        choice, why = pick(s, c)
        decisions.append({"scenario": s["name"], "pattern": s["pattern"], "monthly_cost_usd": c, "choice": choice, "why": why})
        print(f"{s['name']}: {s['pattern']}")
        table([{"option": k, "usd_per_month": v, "chosen": "<--" if k == choice else ""} for k, v in c.items()],
              ["option", "usd_per_month", "chosen"], floatfmt=".2f")
        for reason in excluded(s):
            print(f"  ruled out: {reason}")
        print(f"  -> {choice}: {why}\n")

    steady = SCENARIOS[0]
    per_instance_target = int(rps_per_instance * TARGET_UTILISATION * 60)    # InvocationsPerInstance is per minute
    min_cap = max(1, math.ceil(steady["requests_per_month"] / (30 * 24 * 3600) / (rps_per_instance * TARGET_UTILISATION)))
    max_cap = max(min_cap + 1, math.ceil(steady["peak_rps"] / (rps_per_instance * TARGET_UTILISATION)))
    scaling = {
        "scalable_target": {"ServiceNamespace": "sagemaker", "ResourceId": "endpoint/<endpoint-name>/variant/AllTraffic",
                            "ScalableDimension": "sagemaker:variant:DesiredInstanceCount",
                            "MinCapacity": min_cap, "MaxCapacity": max_cap},
        "target_tracking_policy": {
            "PolicyName": "invocations-per-instance", "PolicyType": "TargetTrackingScaling",
            "TargetTrackingScalingPolicyConfiguration": {
                "TargetValue": per_instance_target,
                "PredefinedMetricSpecification": {"PredefinedMetricType": "SageMakerVariantInvocationsPerInstance"},
                "ScaleOutCooldown": 60, "ScaleInCooldown": 300}},
        "scheduled_actions": [
            {"ScheduledActionName": "business-hours-floor", "Schedule": "cron(0 7 ? * MON-FRI *)",
             "ScalableTargetAction": {"MinCapacity": min_cap + 1, "MaxCapacity": max_cap}},
            {"ScheduledActionName": "night-floor", "Schedule": "cron(0 20 ? * MON-FRI *)",
             "ScalableTargetAction": {"MinCapacity": min_cap, "MaxCapacity": max_cap}}],
        "notes": ["TargetValue = sustainable req/s per instance x 50% headroom x 60 (the metric is invocations per minute).",
                  "Scale out fast (60 s), scale in slowly (300 s) to avoid flapping.",
                  "Scheduled actions raise the floor before a known peak; target tracking still handles surprises.",
                  "Load-test the real instance type (or run Inference Recommender) before trusting these numbers."],
    }
    print("auto scaling for 'card authorisation':")
    print(f"  min {min_cap} / max {max_cap} instances, target {per_instance_target} invocations per instance per minute")
    print("  scheduled: raise the floor at 07:00 on weekdays, lower it at 20:00")
    write_json(out("deployment_decisions.json"), decisions)
    write_json(out("autoscaling.json"), scaling)
    print(json.dumps(scaling["target_tracking_policy"]["TargetTrackingScalingPolicyConfiguration"], indent=2))


if __name__ == "__main__":
    main()
