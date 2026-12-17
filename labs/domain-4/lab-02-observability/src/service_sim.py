"""Simulate 3 hours of an inference service writing CloudWatch Embedded Metric Format (EMF) log lines.

At minute 95 model v8 is deployed together with a client change that sends monthly_fee as "$39.00".
v8's input parser rejects those requests (ValueError) and its fallback path is slow. A low rate of
unrelated feature-store timeouts runs all the time, so the incident has to be told apart from noise.
"""
import json
import random
from datetime import datetime, timedelta, timezone

from aws_ml_course.labkit import out

START = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
DEPLOY_MIN = 95
DURATION_MIN = 180


def emf(ts: datetime, version: str, latency: float, error: int, extra: dict) -> dict:
    return {"_aws": {"Timestamp": int(ts.timestamp() * 1000),
                     "CloudWatchMetrics": [{"Namespace": "MLA/ChurnInference", "Dimensions": [["ModelVersion"]],
                                            "Metrics": [{"Name": "LatencyMs", "Unit": "Milliseconds"},
                                                        {"Name": "Error", "Unit": "Count"}]}]},
            "ModelVersion": version, "LatencyMs": round(latency, 1), "Error": error} | extra


def main():
    rng = random.Random(11)
    lines, t, n = [], START, 0
    while t < START + timedelta(minutes=DURATION_MIN):
        n += 1
        minute = (t - START).total_seconds() / 60
        version = "v8" if minute >= DEPLOY_MIN else "v7"
        new_client = minute >= DEPLOY_MIN - 2 and rng.random() < 0.20      # client rollout starts just before
        latency = rng.lognormvariate(4.0, 0.35)                              # ~55 ms median
        rec = {"requestId": f"req-{n:06d}", "level": "INFO"}
        error = 0
        if rng.random() < 0.003:
            error, latency = 1, 1000 + rng.random() * 200
            rec |= {"level": "ERROR", "errorType": "TimeoutError", "message": "feature store read timed out after 1000 ms"}
        elif new_client and version == "v8":
            error, latency = 1, latency + rng.uniform(600, 1400)
            rec |= {"level": "ERROR", "errorType": "ValueError",
                    "message": "could not convert string to float: '$39.00' (field monthly_fee)"}
        elif version == "v8":
            latency *= 1.15
        if not error:
            rec["prediction"] = round(rng.random(), 3)
        lines.append(json.dumps(emf(t, version, latency, error, rec)))
        t += timedelta(seconds=rng.expovariate(1 / 2.0))                     # ~0.5 requests per second
    out("logs").mkdir(parents=True, exist_ok=True)
    out("logs", "inference.log").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} EMF log lines to output/logs/inference.log "
          f"({START:%H:%M}-{(START + timedelta(minutes=DURATION_MIN)):%H:%M} UTC)")
    print(f'example: {lines[0][:160]}...')


if __name__ == "__main__":
    main()
