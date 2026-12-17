"""Static checks for an Amazon States Language definition, before anything is deployed.

Checks: StartAt exists; every Next/Default/Choice/Catch target exists; every state is reachable;
non-terminal states have Next or End; Choice states have a Default; at least one terminal state;
every SageMaker/Glue .sync task has Retry, Catch and TimeoutSeconds; the machine has TimeoutSeconds.
AWS-side equivalent: aws stepfunctions validate-state-machine-definition (lab README).
"""
import argparse
import sys

from asl import load
from aws_ml_course.labkit import write_json

TERMINAL = {"Succeed", "Fail"}


def targets(state: dict) -> list[str]:
    out = [state.get("Next"), state.get("Default")]
    out += [c.get("Next") for c in state.get("Choices", [])]
    out += [c.get("Next") for c in state.get("Catch", [])]
    return [t for t in out if t]


def problems(defn: dict) -> list[str]:
    found = []
    states = defn.get("States", {})
    if defn.get("StartAt") not in states:
        found.append(f"StartAt '{defn.get('StartAt')}' is not a state")
    for name, st in states.items():
        for t in targets(st):
            if t not in states:
                found.append(f"{name}: transition to missing state '{t}'")
        kind = st.get("Type")
        if kind == "Choice" and "Default" not in st:
            found.append(f"{name}: Choice without Default (States.NoChoiceMatched fails the execution)")
        if kind not in TERMINAL | {"Choice"} and not st.get("Next") and not st.get("End"):
            found.append(f"{name}: no Next and no End")
        res = st.get("Resource", "")
        if kind == "Task" and res.endswith(".sync"):
            for key in ("Retry", "Catch", "TimeoutSeconds"):
                if key not in st:
                    found.append(f"{name}: long-running .sync task without {key}")
    seen, todo = set(), [defn.get("StartAt")]
    while todo:
        s = todo.pop()
        if s in seen or s not in states:
            continue
        seen.add(s)
        todo += targets(states[s])
    for name in states:
        if name not in seen:
            found.append(f"{name}: unreachable from StartAt")
    if not any(st.get("Type") in TERMINAL or st.get("End") for st in states.values()):
        found.append("no terminal state (Succeed, Fail or End: true)")
    if "TimeoutSeconds" not in defn:
        found.append("state machine has no TimeoutSeconds (a Standard execution can otherwise run for a year)")
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("definition")
    ap.add_argument("--expect-problems", action="store_true", help="exit 0 only if problems are found")
    a = ap.parse_args()
    defn = load(a.definition)
    found = problems(defn)
    print(f"{a.definition}: {len(defn['States'])} states, {len(found)} problem(s)")
    for p in found:
        print(f"  - {p}")
    name = "broken" if a.expect_problems else "retrain"
    write_json(f"output/validation_{name}.json", {"definition": a.definition, "problems": found})
    if a.expect_problems:
        return 0 if found else 1
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
