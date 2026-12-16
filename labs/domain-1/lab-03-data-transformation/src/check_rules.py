"""Run the validation rules against a CSV and write a JSON report."""
import argparse
import sys

import pandas as pd

from aws_ml_course.labkit import heading, table, write_json
from rules import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--report", required=True)
ap.add_argument("--strict", action="store_true", help="exit 1 if any rule fails")
a = ap.parse_args()
results = evaluate(pd.read_csv(a.csv))
heading(f"Validation of {a.csv}")
table([{**r, "passed": "PASS" if r["passed"] else "FAIL"} for r in results], ["rule", "passed", "observed", "dqdl"])
failed = [r for r in results if not r["passed"]]
write_json(a.report, {"file": a.csv, "failed": len(failed), "results": results})
print(f"\n{len(failed)} of {len(results)} rules failed")
sys.exit(1 if (a.strict and failed) else 0)
