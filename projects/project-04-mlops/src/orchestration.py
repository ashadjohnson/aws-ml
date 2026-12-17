"""Check and exercise the orchestration layer without AWS:

1. Static checks on the Step Functions definition (reachability, dangling Next, Catch/Timeout on every Task, a way
   out of the polling loop, a state machine timeout).
2. Simulated executions with mocked SageMaker and SNS: new-data event, scheduled event, pipeline failure, start throttled.
3. EventBridge pattern matching: which sample events (and the registry's real approval events) hit which rule.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from aws_ml_course.labkit import out, table, write_json  # noqa: E402

VALUES = {"pipeline_name": "mla-academy-p4-fraud", "topic_arn": "arn:aws:sns:us-east-1:111122223333:mla-academy-p4",
          "bucket": "mla-local-bucket", "model_package_group": "mla-fraud-detector"}


def load_template(path: str | Path, values: dict | None = None) -> dict:
    text = Path(path).read_text()
    vals = VALUES | (values or {})
    missing = set(re.findall(r"\$\{(\w+)\}", text)) - set(vals)
    if missing:
        raise SystemExit(f"{path}: unfilled placeholders {sorted(missing)}")
    return json.loads(re.sub(r"\$\{(\w+)\}", lambda m: vals[m.group(1)], text))


# ---------------------------------------------------------------- static checks
def validate_asl(asl: dict) -> list[str]:
    states, problems = asl.get("States", {}), []
    if asl.get("StartAt") not in states:
        problems.append(f"StartAt {asl.get('StartAt')!r} is not a state")
    if not asl.get("TimeoutSeconds"):
        problems.append("no state machine TimeoutSeconds: a stuck poll loop would run for a year")
    edges = {}
    for name, s in states.items():
        nxt = [s.get("Next"), s.get("Default")] + [c.get("Next") for c in s.get("Choices", [])] + [c.get("Next") for c in s.get("Catch", [])]
        nxt = [n for n in nxt if n]
        edges[name] = nxt
        for n in nxt:
            if n not in states:
                problems.append(f"{name}: Next {n!r} does not exist")
        if s["Type"] not in ("Choice", "Succeed", "Fail") and not s.get("Next") and not s.get("End"):
            problems.append(f"{name}: needs Next or End")
        if s["Type"] == "Task":
            if "TimeoutSeconds" not in s:
                problems.append(f"{name}: Task without TimeoutSeconds")
            notifier = s["Resource"].endswith(":::sns:publish")
            if not notifier and not s.get("Catch"):
                problems.append(f"{name}: Task without Catch (a failure would end the execution without a notification)")
            if notifier and not s.get("Retry"):
                problems.append(f"{name}: notification Task without Retry (a throttled publish would lose the alert)")
    seen, todo = set(), [asl.get("StartAt")]
    while todo:
        n = todo.pop()
        if n in seen or n not in states:
            continue
        seen.add(n)
        todo += edges[n]
    problems += [f"{n}: unreachable" for n in states if n not in seen]
    terminal = {n for n, s in states.items() if s["Type"] in ("Succeed", "Fail") or s.get("End")}

    def reaches_terminal(n, path=()):
        if n in terminal:
            return True
        return any(reaches_terminal(m, path + (n,)) for m in edges.get(n, []) if m not in path)
    problems += [f"{n}: no path to a terminal state" for n in states if n in seen and not reaches_terminal(n)]
    return problems


# ---------------------------------------------------------------- tiny interpreter
def get_path(data, path: str, ctx: dict):
    if path.startswith("$$."):
        data, path = ctx, "$." + path[3:]
    cur = data
    for part in [p for p in path[2:].split(".") if p] if path != "$" else []:
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(path)
        cur = cur[part]
    return cur


def set_path(data: dict, path: str | None, value):
    if path is None:
        return data
    if path == "$":
        return value
    data = json.loads(json.dumps(data))
    cur = data
    parts = path[2:].split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value
    return data


def resolve(params, data, ctx):
    if isinstance(params, dict):
        res = {}
        for k, v in params.items():
            if k.endswith(".$"):
                res[k[:-2]] = intrinsic(v, data, ctx)
            else:
                res[k] = resolve(v, data, ctx)
        return res
    if isinstance(params, list):
        return [resolve(v, data, ctx) for v in params]
    return params


def intrinsic(expr: str, data, ctx):
    m = re.match(r"States\.Format\('(.*?)',\s*(.*)\)$", expr)
    if m:
        args = [get_path(data, a.strip(), ctx) for a in m.group(2).split(",")]
        text = m.group(1)
        for a in args:
            text = text.replace("{}", str(a), 1)
        return text
    if expr.startswith("States.JsonToString("):
        return json.dumps(get_path(data, expr[len("States.JsonToString("):-1], ctx))
    return get_path(data, expr, ctx)


def choice_matches(rule: dict, data, ctx) -> bool:
    try:
        value = get_path(data, rule["Variable"], ctx)
        present = True
    except KeyError:
        value, present = None, False
    if "IsPresent" in rule:
        return present == rule["IsPresent"]
    if "StringEquals" in rule:
        return present and value == rule["StringEquals"]
    if "BooleanEquals" in rule:
        return present and value is rule["BooleanEquals"]
    raise ValueError(f"unsupported choice rule {rule}")


class TaskError(Exception):
    def __init__(self, error):
        super().__init__(error)
        self.error = error


def execute(asl: dict, data: dict, mocks: dict, name: str = "exec-1", max_steps: int = 100) -> dict:
    ctx, state, trace, calls = {"Execution": {"Name": name}}, asl["StartAt"], [], []
    for _ in range(max_steps):
        s = asl["States"][state]
        trace.append(state)
        if s["Type"] == "Succeed":
            return {"status": "SUCCEEDED", "trace": trace, "calls": calls, "output": data}
        if s["Type"] == "Fail":
            return {"status": "FAILED", "trace": trace, "calls": calls, "error": s.get("Error")}
        if s["Type"] == "Choice":
            state = next((c["Next"] for c in s["Choices"] if choice_matches(c, data, ctx)), s.get("Default"))
            continue
        if s["Type"] == "Wait":
            state = s["Next"]
            continue
        if s["Type"] == "Task":
            params = resolve(s.get("Parameters", {}), data, ctx)
            action = s["Resource"].split(":::")[-1]
            attempts = 0
            while True:
                try:
                    result = mocks[action](params)
                    calls.append((action, params))
                    break
                except TaskError as exc:
                    retry = next((r for r in s.get("Retry", []) if exc.error in r["ErrorEquals"] or "States.ALL" in r["ErrorEquals"]), None)
                    attempts += 1
                    if retry and attempts <= retry["MaxAttempts"]:
                        trace.append(f"{state} (retry {attempts})")
                        continue
                    catch = next((c for c in s.get("Catch", []) if exc.error in c["ErrorEquals"] or "States.ALL" in c["ErrorEquals"]), None)
                    if not catch:
                        return {"status": "FAILED", "trace": trace, "calls": calls, "error": exc.error}
                    data = set_path(data, catch.get("ResultPath", "$"), {"Error": exc.error})
                    state = catch["Next"]
                    break
            else:  # pragma: no cover
                pass
            if asl["States"][state] is not s:
                continue
            if "ResultSelector" in s:
                result = resolve(s["ResultSelector"], result, ctx)
            data = set_path(data, s.get("ResultPath", "$"), result)
            state = s["Next"]
            continue
        raise ValueError(f"unsupported state type {s['Type']}")
    return {"status": "TIMED_OUT", "trace": trace, "calls": calls}


def sagemaker_mock(statuses: list[str], fail_start_times: int = 0):
    seq, starts = iter(statuses), {"n": 0}

    def start(params):
        starts["n"] += 1
        if starts["n"] <= fail_start_times:
            raise TaskError("SageMaker.SageMakerException")
        return {"PipelineExecutionArn": f"arn:aws:sagemaker:us-east-1:111122223333:pipeline/{params['PipelineName']}/execution/abc123"}

    return {"aws-sdk:sagemaker:startPipelineExecution": start,
            "aws-sdk:sagemaker:describePipelineExecution": lambda p: {"PipelineExecutionStatus": next(seq)},
            "sns:publish": lambda p: {"MessageId": "m-1"}}


# ---------------------------------------------------------------- EventBridge
def matches(pattern, event) -> bool:
    for key, expected in pattern.items():
        if key not in event:
            if isinstance(expected, list) and any(isinstance(e, dict) and e.get("exists") is False for e in expected):
                continue
            return False
        value = event[key]
        if isinstance(expected, dict):
            if not isinstance(value, dict) or not matches(expected, value):
                return False
            continue
        if not any(match_one(e, value) for e in expected):
            return False
    return True


def match_one(e, value) -> bool:
    if not isinstance(e, dict):
        return e == value
    if "prefix" in e:
        return isinstance(value, str) and value.startswith(e["prefix"])
    if "exists" in e:
        return e["exists"]
    if "numeric" in e:
        ops = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b, "=": lambda a, b: a == b}
        n = e["numeric"]
        return all(ops[n[i]](value, n[i + 1]) for i in range(0, len(n), 2))
    raise ValueError(f"unsupported pattern {e}")


def main():
    asl = load_template("statemachine/retraining.asl.json")
    problems = validate_asl(asl)
    print("state machine static checks: " + ("OK" if not problems else f"{len(problems)} problems"))
    for p in problems:
        print("  - " + p)

    new_data = json.loads(Path("events/samples/s3-new-month.json").read_text())
    scheduled = json.loads(Path("events/samples/scheduled.json").read_text())
    scenarios = [
        ("new month lands, pipeline succeeds", new_data, sagemaker_mock(["Executing", "Executing", "Succeeded"]), "SUCCEEDED"),
        ("monthly schedule, pipeline succeeds", scheduled, sagemaker_mock(["Succeeded"]), "SUCCEEDED"),
        ("pipeline fails (Condition step)", new_data, sagemaker_mock(["Executing", "Failed"]), "FAILED"),
        ("start throttled twice, then OK", new_data, sagemaker_mock(["Succeeded"], fail_start_times=2), "SUCCEEDED"),
        ("SageMaker down (start fails 4x)", new_data, sagemaker_mock(["Succeeded"], fail_start_times=4), "FAILED"),
    ]
    rows = []
    for title, event, mocks, expected in scenarios:
        r = execute(asl, event, mocks)
        start = next((p for a, p in r["calls"] if a.endswith("startPipelineExecution")), {})
        notified = [p.get("Subject", "") for a, p in r["calls"] if a == "sns:publish"]
        rows.append({"scenario": title, "status": r["status"], "expected": expected, "ok": r["status"] == expected,
                     "input_data": next((x["Value"] for x in start.get("PipelineParameters", [])),
                                           "(pipeline default)" if start else "(never started)"),
                     "polls": sum(1 for t in r["trace"] if t == "DescribePipeline"), "sns": "; ".join(notified)[:38],
                     "trace": " > ".join(r["trace"])})
    print("\nsimulated executions:")
    table(rows, ["scenario", "status", "ok", "polls", "input_data", "sns"])

    rules = {"new-data -> Step Functions": load_template("events/rule-new-data.json"),
             "model-approved -> CI/CD": load_template("events/rule-model-approved.json")}
    samples = {p.stem: json.loads(p.read_text()) for p in sorted(Path("events/samples").glob("*.json"))}
    if Path("output/events.jsonl").exists():
        for i, line in enumerate(Path("output/events.jsonl").read_text().splitlines()):
            e = json.loads(line)
            samples[f"registry v{e['detail']['ModelPackageVersion']} {e['detail']['ModelApprovalStatus']}"] = e
    routing = [{"event": name, **{rule: "MATCH" if matches(p, ev) else "-" for rule, p in rules.items()}} for name, ev in samples.items()]
    print("\nEventBridge routing (sample events + the registry's own events):")
    table(routing, ["event", *rules])
    schedule = json.loads(Path("events/rule-monthly-schedule.json").read_text())
    print(f"\nschedule rule: {schedule['ScheduleExpression']} - {schedule['Description']}")
    write_json(out("orchestration.json"), {"asl_problems": problems, "executions": rows, "routing": routing})
    sys.exit(0 if not problems and all(r["ok"] for r in rows) else 1)


if __name__ == "__main__":
    main()
