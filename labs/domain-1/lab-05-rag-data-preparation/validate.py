"""Validate D1-L10-LAB."""
import json
from pathlib import Path

from aws_ml_course.labkit import Checks, read_json

c = Checks("D1-L10-LAB")
for s in ("small", "large"):
    p = Path(f"output/chunks_{s}.jsonl")
    if c.file(p, f"{s} chunks written", "run step 1"):
        first = json.loads(p.read_text().splitlines()[0])
        c.require({"doc_id", "category"} <= set(first["metadata"]), f"{s} chunks carry doc_id/category metadata")
if c.file("output/retrieval_eval.json", hint="run step 3"):
    r = read_json("output/retrieval_eval.json")
    c.require(all(x["recall@3"] >= x["recall@1"] for x in r["results"]), "recall@3 >= recall@1 for every strategy")
    c.require(max(x["recall@3"] for x in r["results"]) >= 0.8, "best strategy reaches recall@3 >= 0.8")
if c.file("output/answer_scores.json", hint="run step 3"):
    a = read_json("output/answer_scores.json")
    c.require(0 < a["mean"]["rougeL"] <= 1 and 0 < a["mean"]["bleu"] <= 1, "ROUGE-L and BLEU computed in (0, 1]")
    c.require(all(r["citation"] for r in a["rows"]), "every answer carries a chunk citation")
if c.file("output/jsonl_report.json", hint="run step 4"):
    kinds = {i["issue"] for i in read_json("output/jsonl_report.json")["issues"]}
    expected = {"invalid_json", "missing_field", "duplicate", "too_long", "pii_email", "pii_phone", "pii_card"}
    c.require(expected <= kinds, f"validator found all planted issue types (missing: {sorted(expected - kinds) or 'none'})")
c.finish()
