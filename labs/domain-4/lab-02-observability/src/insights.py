"""A mini CloudWatch Logs Insights engine over the EMF log file.

Supported commands (pipe-separated, like Logs Insights):
  fields a, b, c
  filter <field> (=|!=|>|>=|<|<=) <value>  [and ...]      filter <field> like /regex/
  stats count(*) as n, avg(f), pct(f, 99), max(f) [by field[, field]]
  sort <field> [asc|desc]
  limit <n>
Run as a script to execute the lab's investigation queries; or pass your own query:
  python src/insights.py "filter Error = 1 | stats count(*) by errorType"
"""
import re
import statistics
import sys

import numpy as np

from logs import read_records
from aws_ml_course.labkit import write_json

OPS = {"=": lambda a, b: a == b, "!=": lambda a, b: a != b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
       "<": lambda a, b: a < b, "<=": lambda a, b: a <= b}


def literal(text: str):
    text = text.strip()
    if text[:1] in "'\"":
        return text[1:-1]
    try:
        return float(text) if "." in text else int(text)
    except ValueError:
        return text


def apply_filter(rows, expr):
    clauses = re.split(r"\s+and\s+", expr.strip())
    for clause in clauses:
        m = re.fullmatch(r"(@?\w+)\s+like\s+/(.*)/", clause.strip())
        if m:
            field, rx = m.group(1), re.compile(m.group(2))
            rows = [r for r in rows if rx.search(str(r.get(field, "")))]
            continue
        m = re.fullmatch(r"(@?\w+)\s*(>=|<=|!=|=|>|<)\s*(.+)", clause.strip())
        if not m:
            raise ValueError(f"cannot parse filter: {clause}")
        field, op, value = m.group(1), m.group(2), literal(m.group(3))
        rows = [r for r in rows if field in r and r[field] is not None and OPS[op](r[field], value)]
    return rows


def aggregate(func: str, arg: str, rows):
    if func == "count":
        return len(rows)
    vals = [r[arg] for r in rows if isinstance(r.get(arg), (int, float))]
    if not vals:
        return None
    if func == "avg":
        return round(statistics.fmean(vals), 2)
    if func == "max":
        return max(vals)
    if func == "min":
        return min(vals)
    raise ValueError(func)


def apply_stats(rows, expr):
    by = []
    if " by " in expr:
        expr, by_part = expr.split(" by ", 1)
        by = [b.strip() for b in by_part.split(",")]
    specs = []
    for part in re.findall(r"\w+\([^)]*\)(?:\s+as\s+\w+)?", expr):
        m = re.fullmatch(r"(\w+)\(([^)]*)\)(?:\s+as\s+(\w+))?", part.strip())
        func, args, alias = m.group(1), [a.strip() for a in m.group(2).split(",")], m.group(3)
        specs.append((func, args, alias or f"{func}({m.group(2)})"))
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault(tuple(r.get(b) for b in by), []).append(r)
    result = []
    for key, grp in groups.items():
        row = dict(zip(by, key))
        for func, args, alias in specs:
            if func == "pct":
                vals = [r[args[0]] for r in grp if isinstance(r.get(args[0]), (int, float))]
                row[alias] = round(float(np.percentile(vals, float(args[1]))), 1) if vals else None
            else:
                row[alias] = aggregate(func, args[0], grp)
        result.append(row)
    return result


def run(query: str, records: list[dict]) -> list[dict]:
    rows = records
    for cmd in [c.strip() for c in query.split("|")]:
        verb, _, rest = cmd.partition(" ")
        if verb == "fields":
            names = [f.strip() for f in rest.split(",")]
            rows = [{n: r.get(n) for n in names} for r in rows]
        elif verb == "filter":
            rows = apply_filter(rows, rest)
        elif verb == "stats":
            rows = apply_stats(rows, rest)
        elif verb == "sort":
            field, *direction = rest.split()
            rows = sorted(rows, key=lambda r: (r.get(field) is None, r.get(field)),
                          reverse=bool(direction) and direction[0] == "desc")
        elif verb == "limit":
            rows = rows[: int(rest)]
        else:
            raise ValueError(f"unsupported command: {verb}")
    return rows


INVESTIGATION = [
    ("errors_by_type_and_version", "filter Error = 1 | stats count(*) as errors by errorType, ModelVersion | sort errors desc"),
    ("first_value_error", "filter errorType = 'ValueError' | fields @timestamp, requestId, ModelVersion, message | sort @timestamp asc | limit 1"),
    ("latency_by_version", "stats count(*) as requests, pct(LatencyMs, 50) as p50, pct(LatencyMs, 99) as p99 by ModelVersion"),
    ("latency_of_successful_v8", "filter ModelVersion = 'v8' and Error = 0 | stats pct(LatencyMs, 99) as p99_ok by ModelVersion"),
    ("top_messages", "filter level = 'ERROR' | stats count(*) as n by message | sort n desc | limit 3"),
]


def show(rows):
    for r in rows:
        print("   ", {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in r.items()})


def main():
    records = read_records()
    if len(sys.argv) > 1:
        show(run(sys.argv[1], records))
        return
    results = {}
    for name, q in INVESTIGATION:
        print(f"\n[{name}]  {q}")
        rows = run(q, records)
        show(rows)
        results[name] = {"query": q, "rows": [{k: (v.isoformat() if hasattr(v, "isoformat") else v)
                                               for k, v in r.items()} for r in rows]}
    write_json("output/insights.json", results)


if __name__ == "__main__":
    main()
