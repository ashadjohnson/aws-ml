"""Validate D3-L01-LAB."""
import json
import tarfile

from aws_ml_course.labkit import Checks, read_json

c = Checks("D3-L01-LAB")
if c.file("output/model.tar.gz", "model.tar.gz packaged", "run step 2"):
    names = set(tarfile.open("output/model.tar.gz").getnames())
    c.require({"model.joblib", "code/inference.py", "code/requirements.txt"} <= names, "archive layout matches the container contract")
if c.file("output/handler_tests.json", "handler tests ran", "run step 3"):
    t = read_json("output/handler_tests.json")
    c.require(len(t) >= 5 and all(v == "passed" for v in t.values()), f"all {len(t)} handler tests passed")
if c.file("output/serve_smoke.json", "local server exercised", "run step 4"):
    s = read_json("output/serve_smoke.json")
    c.require(s["ping"]["status"] == 200, "GET /ping returns 200")
    c.require(s["csv"]["status"] == 200 and len(json.loads(s["csv"]["body"])["predictions"]) == 5, "CSV invocation returns 5 predictions")
    c.require(s["json"]["status"] == 200, "JSON invocation with Accept: text/csv works")
    c.require(s["bad_content_type"]["status"] == 415, "unsupported content type returns 415")
c.finish()
