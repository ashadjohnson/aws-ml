"""Evaluate CloudWatch-style alarms over the 5-minute metrics and write the incident report.

Alarm semantics reproduced: threshold + comparison, "M out of N" datapoints to alarm, OK when the
condition clears, and a composite alarm (AND of two alarms) that pages only when both fire.
"""
import json
from datetime import datetime, timezone

from aws_ml_course.labkit import read_json, table, write_json

ALARMS = {
    "p99-latency-high": {"metric": "p99_ms", "op": ">", "threshold": 500, "datapoints": 2, "evaluation_periods": 3},
    "error-rate-high": {"metric": "error_rate", "op": ">", "threshold": 0.05, "datapoints": 2, "evaluation_periods": 3},
    "error-rate-any": {"metric": "error_rate", "op": ">", "threshold": 0.0, "datapoints": 1, "evaluation_periods": 1},
}
COMPOSITE = {"name": "page-oncall", "rule": "ALARM(p99-latency-high) AND ALARM(error-rate-high)"}


def breaching(value, op, threshold) -> bool:
    return value > threshold if op == ">" else value < threshold


def evaluate(series, spec) -> list[str]:
    states, window = [], []
    for point in series:
        window = (window + [breaching(point[spec["metric"]], spec["op"], spec["threshold"])])[-spec["evaluation_periods"]:]
        states.append("ALARM" if sum(window) >= spec["datapoints"] else "OK")
    return states


def first(states, value="ALARM"):
    return next((i for i, s in enumerate(states) if s == value), None)


def main():
    m = read_json("output/metrics.json")
    series = m["series"]
    states = {name: evaluate(series, spec) for name, spec in ALARMS.items()}
    states[COMPOSITE["name"]] = ["ALARM" if a == "ALARM" and b == "ALARM" else "OK"
                                 for a, b in zip(states["p99-latency-high"], states["error-rate-high"])]
    rows = []
    for name, st in states.items():
        transitions = sum(1 for a, b in zip(["OK"] + st, st) if a != b and b == "ALARM")
        i = first(st)
        rows.append({"alarm": name, "first ALARM": series[i]["label"] if i is not None else "-",
                     "times entered ALARM": transitions})
    table(rows, ["alarm", "first ALARM", "times entered ALARM"])

    insights = read_json("output/insights.json")
    first_err = insights["first_value_error"]["rows"][0]
    top = insights["errors_by_type_and_version"]["rows"][0]
    deploy_bin = next(s for s in series if "v8" in s["versions"])
    page_bin = series[first(states["page-oncall"])]
    deploy_time = datetime.fromtimestamp(deploy_bin["time"], tz=timezone.utc)
    page_time = datetime.fromtimestamp(page_bin["time"] + m["bin_minutes"] * 60, tz=timezone.utc)   # end of bin
    report = {
        "summary": "Model v8 rejects requests that send monthly_fee as a currency string; failed requests take the slow "
                   "fallback path, raising p99 latency. Background feature-store timeouts are unrelated noise.",
        "timeline": [
            {"time": deploy_time.isoformat(), "event": "first 5-minute bin served by v8 (deployment)"},
            {"time": first_err["@timestamp"], "event": f"first ValueError ({first_err['requestId']})"},
            {"time": page_time.isoformat(), "event": f"composite alarm {COMPOSITE['name']} enters ALARM"},
        ],
        "detection_minutes_after_deploy": round((page_time - deploy_time).total_seconds() / 60),
        "root_cause": {"errorType": top["errorType"], "model_version": top["ModelVersion"], "count": top["errors"],
                       "evidence": [
                           "all ValueErrors come from v8 (errors_by_type_and_version)",
                           "p99 of successful v8 requests is normal; only failing requests are slow (latency_of_successful_v8)",
                           "message names the field and the bad value (top_messages)"]},
        "noise": {"alarm": "error-rate-any", "times_entered_alarm": rows[2]["times entered ALARM"],
                  "lesson": "a zero-threshold error alarm fires on background timeouts; use a rate threshold and M of N"},
        "remediation": ["roll back to v7 (or shift traffic with a blue/green deployment and auto-rollback on these alarms)",
                        "make the v8 parser accept or reject currency strings explicitly at the API boundary",
                        "add a schema contract test for client payloads to the deployment pipeline"],
        "alarm_states": states,
    }
    write_json("output/incident_report.json", report)
    print(json.dumps({k: report[k] for k in ("summary", "timeline", "detection_minutes_after_deploy")}, indent=2))
    print("wrote output/incident_report.json")


if __name__ == "__main__":
    main()
