"""Run the retraining state machine locally with mocked task results (no AWS calls).

Implements the ASL semantics the exam asks about: Parameters/ResultSelector/ResultPath, Choice rules,
Retry (ErrorEquals, IntervalSeconds, MaxAttempts, BackoffRate), Catch with ResultPath, Succeed/Fail.
Like Step Functions Local "mocked service integrations", each scenario says what each Task returns.
"""
import copy
import json
import re
import sys

from asl import load
from aws_ml_course.labkit import table, write_json


class TaskError(Exception):
    def __init__(self, error: str, cause: str = ""):
        super().__init__(error)
        self.error, self.cause = error, cause


def get_path(data, path: str, context: dict):
    root, rest = (context, path[2:]) if path.startswith("$$") else (data, path[1:])
    cur = root
    for part in [p for p in rest.split(".") if p]:
        cur = cur[part]
    return cur


def set_path(data: dict, path: str | None, value):
    if path is None:                      # ResultPath: null -> keep input, discard result
        return data
    if path == "$":
        return value
    out = copy.deepcopy(data)
    cur = out
    parts = path[2:].split(".")
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value
    return out


def intrinsic(expr: str, data, context):
    m = re.fullmatch(r"States\.(\w+)\((.*)\)", expr.strip())
    fn, raw = m.group(1), m.group(2)
    args = [a.strip() for a in re.split(r",(?=(?:[^']*'[^']*')*[^']*$)", raw)]
    vals = [a[1:-1] if a.startswith("'") else get_path(data, a, context) for a in args]
    if fn == "Format":
        template, rest = vals[0], iter(vals[1:])
        return re.sub(r"\{\}", lambda _: str(next(rest)), template)
    if fn == "JsonToString":
        return json.dumps(vals[0], sort_keys=True)
    raise NotImplementedError(fn)


def render(template, data, context):
    if isinstance(template, dict):
        out = {}
        for k, v in template.items():
            if k.endswith(".$"):
                out[k[:-2]] = intrinsic(v, data, context) if v.startswith("States.") else get_path(data, v, context)
            else:
                out[k] = render(v, data, context)
        return out
    if isinstance(template, list):
        return [render(v, data, context) for v in template]
    return template


def choice_matches(rule: dict, data, context) -> bool:
    if "And" in rule:
        return all(choice_matches(r, data, context) for r in rule["And"])
    if "Or" in rule:
        return any(choice_matches(r, data, context) for r in rule["Or"])
    if "Not" in rule:
        return not choice_matches(rule["Not"], data, context)
    try:
        value = get_path(data, rule["Variable"], context)
    except (KeyError, TypeError):
        return False
    ops = {"BooleanEquals": lambda a, b: a is b, "StringEquals": lambda a, b: a == b,
           "NumericEquals": lambda a, b: a == b, "NumericGreaterThanEquals": lambda a, b: a >= b,
           "NumericLessThan": lambda a, b: a < b, "NumericGreaterThan": lambda a, b: a > b}
    for op, fn in ops.items():
        if op in rule:
            return fn(value, rule[op])
    raise NotImplementedError(rule)


def matches_error(error: str, equals: list[str]) -> bool:
    return error in equals or "States.ALL" in equals


def execute(defn: dict, payload: dict, mocks: dict, name: str) -> dict:
    context = {"Execution": {"Name": name, "Input": payload}}
    data, state_name = payload, defn["StartAt"]
    history, retries, clock = [], 0, 0.0
    calls = {k: 0 for k in mocks}
    while True:
        st = defn["States"][state_name]
        kind = st["Type"]
        history.append(state_name)
        if kind == "Succeed":
            return {"status": "SUCCEEDED", "path": history, "retries": retries, "simulated_wait_s": clock, "output": data}
        if kind == "Fail":
            return {"status": "FAILED", "path": history, "retries": retries, "simulated_wait_s": clock,
                    "error": st.get("Error"), "output": data}
        if kind == "Pass":
            data = set_path(data, st.get("ResultPath", "$"), st.get("Result", data))
        elif kind == "Choice":
            nxt = next((r["Next"] for r in st["Choices"] if choice_matches(r, data, context)), st.get("Default"))
            if nxt is None:
                return {"status": "FAILED", "path": history, "retries": retries, "simulated_wait_s": clock,
                        "error": "States.NoChoiceMatched", "output": data}
            state_name = nxt
            continue
        elif kind == "Task":
            render(st.get("Parameters", {}), data, context)   # fails loudly if a path in Parameters is missing
            attempt = 0
            caught = False
            while True:
                outcomes = mocks.get(state_name, [{"result": {}}])
                outcome = outcomes[min(calls.get(state_name, 0), len(outcomes) - 1)]
                calls[state_name] = calls.get(state_name, 0) + 1
                if "error" not in outcome:
                    result = outcome["result"]
                    if "ResultSelector" in st:
                        result = render(st["ResultSelector"], result, context)
                    data = set_path(data, st.get("ResultPath", "$"), result)
                    break
                err = TaskError(outcome["error"], outcome.get("cause", ""))
                rule = next((r for r in st.get("Retry", []) if matches_error(err.error, r["ErrorEquals"])), None)
                if rule and attempt < rule.get("MaxAttempts", 3):
                    clock += rule.get("IntervalSeconds", 1) * rule.get("BackoffRate", 2.0) ** attempt
                    attempt += 1
                    retries += 1
                    history.append(f"{state_name} (retry {attempt}: {err.error})")
                    continue
                catcher = next((c for c in st.get("Catch", []) if matches_error(err.error, c["ErrorEquals"])), None)
                if not catcher:
                    return {"status": "FAILED", "path": history, "retries": retries, "simulated_wait_s": clock,
                            "error": err.error, "output": data}
                data = set_path(data, catcher.get("ResultPath", "$"), {"Error": err.error, "Cause": err.cause})
                history.append(f"{state_name} -> Catch")
                state_name, caught = catcher["Next"], True
                break
            if caught:
                continue
        if st.get("End"):
            return {"status": "SUCCEEDED", "path": history, "retries": retries, "simulated_wait_s": clock, "output": data}
        state_name = st["Next"]


GOOD_VALIDATION = {"result": {"Payload": {"valid": True, "rows": 25000, "reason": "ok"}}}
TRAINED = {"result": {"TrainingJobName": "churn-exec", "ModelArtifacts": {"S3ModelArtifacts": "s3://mla-local-bucket/models/model.tar.gz"},
                      "FinalMetricDataList": [{"MetricName": "validation:auc", "Value": 0.91}]}}
SNS_OK = {"result": {"MessageId": "m-1"}}

SCENARIOS = [
    ("happy-path", {"key": "raw/2026-12-01.csv"},
     {"ValidateData": [GOOD_VALIDATION], "Train": [TRAINED]}, "SUCCEEDED"),
    ("too-few-rows", {"key": "raw/2026-12-02.csv"},
     {"ValidateData": [{"result": {"Payload": {"valid": True, "rows": 120, "reason": "ok"}}}], "NotifyFailure": [SNS_OK]}, "FAILED"),
    ("throttled-once", {"key": "raw/2026-12-03.csv"},
     {"ValidateData": [GOOD_VALIDATION], "Train": [{"error": "ThrottlingException"}, TRAINED]}, "SUCCEEDED"),
    ("training-keeps-failing", {"key": "raw/2026-12-04.csv"},
     {"ValidateData": [GOOD_VALIDATION], "Train": [{"error": "SageMaker.AmazonSageMakerException", "cause": "ResourceLimitExceeded"}],
      "NotifyFailure": [SNS_OK]}, "FAILED"),
    ("lambda-bug", {"key": "raw/2026-12-05.csv"},
     {"ValidateData": [{"error": "KeyError", "cause": "'rows'"}], "NotifyFailure": [SNS_OK]}, "FAILED"),
]


def main():
    defn = load("statemachine/retrain.asl.json")
    results, rows, ok = [], [], True
    for name, payload, mocks, expected in SCENARIOS:
        r = execute(defn, payload, mocks, name)
        r |= {"scenario": name, "expected": expected}
        results.append(r)
        ok &= r["status"] == expected
        rows.append({"scenario": name, "status": r["status"], "retries": r["retries"],
                     "backoff wait": f"{r['simulated_wait_s']:.0f}s", "path": " > ".join(r["path"])})
        if isinstance(r.get("output"), dict) and "error" in r["output"]:
            print(f"{name}: caught {r['output']['error']['Error']} -> $.error (the SNS message includes it)")
    table(rows, ["scenario", "status", "retries", "backoff wait", "path"])
    write_json("output/executions.json", results)
    print("\nAll scenarios ended as expected." if ok else "\nSome scenarios did not end as expected.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
