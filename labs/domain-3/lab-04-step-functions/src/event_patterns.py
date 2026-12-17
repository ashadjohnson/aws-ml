"""An EventBridge event-pattern matcher, tested against sample events.

Supports the pattern features the exam and real rules use most: exact values (OR within a list,
AND across fields), nested objects, prefix, suffix, anything-but (values, prefix or suffix),
numeric ranges, exists, and equals-ignore-case. AWS-side equivalent:
  aws events test-event-pattern --event-pattern file://rules/<rule>.json --event file://events/<event>.json
"""
import json
import sys
from pathlib import Path

from aws_ml_course.labkit import table, write_json

NUMERIC_OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, "=": lambda a, b: a == b,
               ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}


def numeric_ok(value, spec: list) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    return all(NUMERIC_OPS[op](value, bound) for op, bound in zip(spec[::2], spec[1::2]))


def value_matches(value, matcher, present: bool) -> bool:
    if not isinstance(matcher, dict):
        return present and value == matcher
    (op, arg), = matcher.items()
    if op == "exists":
        return present is arg
    if not present:
        return False
    if op == "prefix":
        return isinstance(value, str) and value.startswith(arg)
    if op == "suffix":
        return isinstance(value, str) and value.endswith(arg)
    if op == "equals-ignore-case":
        return isinstance(value, str) and value.lower() == arg.lower()
    if op == "numeric":
        return numeric_ok(value, arg)
    if op == "anything-but":
        if isinstance(arg, dict):
            return not value_matches(value, arg, present)
        values = arg if isinstance(arg, list) else [arg]
        return value not in values
    raise ValueError(f"unsupported matcher {op}")


def matches(pattern: dict, event: dict) -> bool:
    for key, expected in pattern.items():
        present = key in event
        value = event.get(key)
        if isinstance(expected, dict):                      # nested object
            if not present or not isinstance(value, dict) or not matches(expected, value):
                return False
            continue
        values = value if isinstance(value, list) else [value]   # arrays match if any element matches
        if not any(value_matches(v, m, present) for v in values for m in expected):
            return False
    return True


EXPECTED = {   # rule -> events that must match (all others must not)
    "new-raw-data": {"s3-raw-csv"},
    "model-approved": {"model-approved"},
    "training-failed": {"training-failed"},
    "not-csv-uploads": {"s3-raw-empty", "s3-models-prefix"},
}


def main():
    rules = {p.stem: json.loads(p.read_text()) for p in sorted(Path("rules").glob("*.json"))}
    events = {p.stem: json.loads(p.read_text()) for p in sorted(Path("events").glob("*.json"))}
    rows, report, wrong = [], {}, []
    for rule, pattern in rules.items():
        hits = {name for name, ev in events.items() if matches(pattern, ev)}
        report[rule] = sorted(hits)
        if rule in EXPECTED and hits != EXPECTED[rule]:
            wrong.append(f"{rule}: matched {sorted(hits)}, expected {sorted(EXPECTED[rule])}")
        rows.append({"rule": rule, "matched events": ", ".join(sorted(hits)) or "-"})
    table(rows, ["rule", "matched events"])
    print("\nWhy some events did not match new-raw-data:")
    print("  s3-raw-empty      size 0 fails {\"numeric\": [\">\", 0]} (filters _SUCCESS markers)")
    print("  s3-models-prefix  key does not start with raw/ (a rule on models/ would loop retraining)")
    print("  s3-other-bucket   bucket name differs")
    write_json("output/pattern_matches.json", {"matches": report, "errors": wrong})
    for w in wrong:
        print("MISMATCH", w)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
