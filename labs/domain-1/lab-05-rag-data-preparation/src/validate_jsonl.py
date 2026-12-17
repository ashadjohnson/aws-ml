"""Step 4 - validate a fine-tuning dataset (prompt/completion JSONL, as used for Bedrock model customization)."""
import argparse
import hashlib
import json
import re
import sys

from aws_ml_course.labkit import heading, out, write_json

PII = {"email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
       "phone": re.compile(r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b"),
       "card": re.compile(r"\b(?:\d[ -]?){13,16}\b")}


def validate(path: str, max_chars: int = 2000) -> dict:
    issues, seen, valid = [], {}, 0
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            issues.append({"line": n, "issue": "invalid_json", "detail": str(exc)[:60]})
            continue
        missing = {"prompt", "completion"} - set(rec)
        if missing:
            issues.append({"line": n, "issue": "missing_field", "detail": sorted(missing)})
            continue
        text = rec["prompt"] + rec["completion"]
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest in seen:
            issues.append({"line": n, "issue": "duplicate", "detail": f"same as line {seen[digest]}"})
        seen.setdefault(digest, n)
        if len(text) > max_chars:
            issues.append({"line": n, "issue": "too_long", "detail": f"{len(text)} chars > {max_chars}"})
        for kind, rx in PII.items():
            if rx.search(text):
                issues.append({"line": n, "issue": f"pii_{kind}", "detail": rx.search(text).group()[:4] + "..."})
        valid += 1
    return {"file": path, "parsed_records": valid, "issues": issues}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--max-chars", type=int, default=2000)
    a = ap.parse_args()
    report = validate(a.path, a.max_chars)
    heading(f"Fine-tuning data validation: {a.path}")
    for i in report["issues"]:
        print(f"  line {i['line']:>3}  {i['issue']:<14} {i['detail']}")
    print(f"\n{report['parsed_records']} records parsed, {len(report['issues'])} issues")
    write_json(out("jsonl_report.json"), report)
    sys.exit(0)
