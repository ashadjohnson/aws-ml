"""Validate D4-L07-LAB outputs."""
import json
from pathlib import Path

from aws_ml_course.labkit import Checks

c = Checks("D4-L07-LAB")
o = Path("output")
ins, sec = o / "findings_insecure.json", o / "findings_secure.json"
if c.file(ins, "insecure configuration validated", hint="run step 1"):
    rules = {f["rule"] for f in json.loads(ins.read_text())}
    for rid, what in [("NET-02", "missing VPC endpoints"), ("SG-01", "open security group"), ("SM-07", "notebook internet access"),
                      ("SM-04", "missing KMS keys"), ("S3-03", "bucket without TLS enforcement"), ("SM-09", "Studio not VpcOnly")]:
        c.require(rid in rules, f"validator caught {rid}: {what}")
if c.file(sec, "secure configuration validated", hint="run step 2"):
    c.require(json.loads(sec.read_text()) == [], "hardened configuration has no findings")
tf = o / "terraform_check.json"
if c.file(tf, "Terraform module checked", hint="run step 4"):
    rules = json.loads(tf.read_text())["rules"]
    c.require(all(r["passed"] for r in rules), f"Terraform module passes all {len(rules)} static rules")
prog = o / "practice_progress.json"
if prog.exists():
    p = json.loads(prog.read_text())
    print(f"  INFO  practice config: {p['total'] - p['remaining']} of {p['total']} findings fixed (not graded)")
c.finish()
