"""Deployment guardrails simulation: blue/green updates with all-at-once, canary and linear traffic shifting,
CloudWatch alarms and automatic rollback (SageMaker UpdateEndpoint with DeploymentConfig).

Two releases are rolled out to a 150 req/s endpoint: a good one, and a bad one whose new inference code fails 6%
of requests. For each strategy we count customer requests that failed and how quickly the alarm rolled back."""
import numpy as np

from aws_ml_course.labkit import out, table, write_json

RPS = 150
ALARM_ERROR_RATE = 0.01          # alarm on the NEW (green) fleet: 5XX rate > 1% ...
ALARM_PERIODS = 2                # ... for 2 consecutive 1-minute periods
STRATEGIES = {
    "all at once": [(1.0, 10)],                                   # (traffic share to green, bake minutes)
    "canary 10%": [(0.10, 10), (1.0, 10)],
    "linear 25% x 4": [(0.25, 5), (0.50, 5), (0.75, 5), (1.0, 5)],
}
RELEASES = {"v2 good": 0.001, "v2 bad (6% errors)": 0.06}


def rollout(steps, green_error_rate, rng) -> dict:
    failed, breaches, minute = 0, 0, 0
    for share, bake in steps:
        for _ in range(bake):
            minute += 1
            green_requests = rng.poisson(RPS * 60 * share)
            green_failed = rng.binomial(green_requests, green_error_rate)
            failed += green_failed
            breaches = breaches + 1 if green_failed / max(green_requests, 1) > ALARM_ERROR_RATE else 0
            if breaches >= ALARM_PERIODS:
                return {"outcome": "rolled back", "minutes": minute, "failed_requests": int(failed), "max_share": share}
    return {"outcome": "completed", "minutes": minute, "failed_requests": int(failed), "max_share": 1.0}


def main():
    rng = np.random.default_rng(11)
    rows = []
    for release, err in RELEASES.items():
        for name, steps in STRATEGIES.items():
            r = rollout(steps, err, rng)
            rows.append({"release": release, "strategy": name, **r})
    table(rows, ["release", "strategy", "outcome", "minutes", "max_share", "failed_requests"])
    bad = {r["strategy"]: r["failed_requests"] for r in rows if r["release"].startswith("v2 bad")}
    print(f"\nbad release: canary exposed {bad['canary 10%']:,} failed requests vs {bad['all at once']:,} all at once "
          f"({bad['all at once'] / max(bad['canary 10%'], 1):.0f}x fewer). Blue stays provisioned until the bake ends, so rollback "
          "is a traffic switch, not a redeploy.")
    print("Also: shadow variants (shadow testing) copy live traffic to a candidate without returning its answers - "
          "use them when even 10% of customers is too many.")
    deployment_config = {
        "BlueGreenUpdatePolicy": {
            "TrafficRoutingConfiguration": {"Type": "CANARY", "WaitIntervalInSeconds": 600,
                                            "CanarySize": {"Type": "CAPACITY_PERCENT", "Value": 10}},
            "TerminationWaitInSeconds": 600, "MaximumExecutionTimeoutInSeconds": 3600},
        "AutoRollbackConfiguration": {"Alarms": [{"AlarmName": "<endpoint>-green-5xx-rate"},
                                                 {"AlarmName": "<endpoint>-green-model-latency-p99"}]},
    }
    write_json(out("rollout_simulation.json"), {"results": rows, "deployment_config": deployment_config})
    print("\nUpdateEndpoint DeploymentConfig written to output/rollout_simulation.json")


if __name__ == "__main__":
    main()
