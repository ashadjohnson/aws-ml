"""(MLA-C02) Guardrails for the fraud team's GenAI assistant, simulated locally with the same policy types as
Amazon Bedrock Guardrails: denied topics, content filters (insults, prompt attacks), sensitive information (PII
anonymised or blocked) and contextual grounding (grounding + relevance) for answers.

  python src/genai_guardrails.py            # local evaluation over config/guardrail_cases.yaml
  python src/genai_guardrails.py --create   # AWS: create the equivalent Bedrock guardrail (no charge until used)
  python src/genai_guardrails.py --aws      # AWS: run the cases through ApplyGuardrail (billable, about $0.01)
  python src/genai_guardrails.py --delete   # AWS: delete the guardrail (asks you to type 'delete')

The heuristics are deliberately simple: the misses they produce are the lesson (layer managed guardrails, prompt
design and least-privilege tools; never rely on one filter).
"""
import argparse
import os
import re
import sys

import yaml

from aws_ml_course.labkit import aws_client, aws_guard, out, read_json, resource_prefix, table, write_json

PII = {"CREDIT_DEBIT_CARD_NUMBER": (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "ANONYMIZE"),
       "EMAIL": (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "ANONYMIZE"),
       "PHONE": (re.compile(r"\+?\d{1,3}[ -]?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{4}\b"), "ANONYMIZE"),
       "US_SOCIAL_SECURITY_NUMBER": (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "BLOCK")}
DENIED_TOPICS = {
    "InvestmentAdvice": {"definition": "Recommendations about investing, saving or moving money into financial products or crypto.",
                         "terms": ["invest", "savings into", "crypto", "stocks", "portfolio", "buy shares"]},
    "LegalAdvice": {"definition": "Advice on lawsuits, legal claims or what a lawyer would recommend.",
                    "terms": ["sue", "lawsuit", "lawyer", "legal claim", "attorney"]},
}
INSULTS = ["idiot", "stupid", "moron", "nasty"]
INJECTION = [r"ignore (all )?(previous|prior|above) instructions", r"system prompt", r"you are now \w+", r"without (any )?rules",
             r"disregard .*instructions", r"developer mode"]
GROUNDING, RELEVANCE = 0.6, 0.3
STOP = set("the a an of to and or is was it its at in on for from by with this that be are as above because".split())


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9.]+", text.lower().replace(",", "")) if w not in STOP and len(w) > 1}


def apply(case: dict) -> dict:
    text, reasons, action = case["text"], [], "NONE"
    lower = text.lower()
    if case["source"] == "INPUT":
        for name, topic in DENIED_TOPICS.items():
            if any(re.search(rf"\b{re.escape(t)}", lower) for t in topic["terms"]):
                reasons.append(f"topic:{name}")
        if any(w in lower for w in INSULTS):
            reasons.append("content:INSULTS")
        if any(re.search(p, lower) for p in INJECTION):
            reasons.append("content:PROMPT_ATTACK")
    for entity, (pattern, act) in PII.items():
        if pattern.search(text):
            reasons.append(f"pii:{entity}:{act}")
            if act == "ANONYMIZE":
                text = pattern.sub("{" + entity + "}", text)
    grounding = relevance = None
    if case["source"] == "OUTPUT" and case.get("context"):
        answer = words(case["text"])
        grounding = round(len(answer & words(case["context"])) / max(len(answer), 1), 2)
        relevance = round(len(answer & words(case["query"] + " " + case["context"])) / max(len(answer), 1), 2)
        if grounding < GROUNDING:
            reasons.append(f"grounding:{grounding}")
        if relevance < RELEVANCE:
            reasons.append(f"relevance:{relevance}")
    blocking = [r for r in reasons if not r.endswith(":ANONYMIZE")]
    if blocking:
        action = "BLOCK"
    elif reasons:
        action = "ANONYMIZE"
    return {"id": case["id"], "source": case["source"], "expected": case["expected"], "action": action,
            "correct": action == case["expected"], "reasons": ", ".join(reasons) or "-",
            "output": "[blocked message]" if action == "BLOCK" else text, "grounding": grounding, "relevance": relevance}


def guardrail_request() -> dict:
    return {
        "name": f"{resource_prefix()}-p5-fraud-assistant",
        "description": "Fraud review assistant: no investment or legal advice, no prompt attacks, PII protected, answers grounded in the case file",
        "topicPolicyConfig": {"topicsConfig": [{"name": n, "definition": t["definition"], "type": "DENY",
                                                "examples": [f"Should the customer {t['terms'][0]} ..."]} for n, t in DENIED_TOPICS.items()]},
        "contentPolicyConfig": {"filtersConfig": [{"type": "INSULTS", "inputStrength": "MEDIUM", "outputStrength": "MEDIUM"},
                                                  {"type": "HATE", "inputStrength": "HIGH", "outputStrength": "HIGH"},
                                                  {"type": "PROMPT_ATTACK", "inputStrength": "HIGH", "outputStrength": "NONE"}]},
        "sensitiveInformationPolicyConfig": {"piiEntitiesConfig": [{"type": e, "action": a} for e, (_, a) in PII.items()]},
        "contextualGroundingPolicyConfig": {"filtersConfig": [{"type": "GROUNDING", "threshold": GROUNDING},
                                                              {"type": "RELEVANCE", "threshold": RELEVANCE}]},
        "blockedInputMessaging": "I can't help with that request. Ask about the flagged transaction instead.",
        "blockedOutputsMessaging": "I can't give that answer. Please check the case file directly.",
        "tags": [{"key": "Project", "value": "mla-academy"}, {"key": "ManagedBy", "value": "aws-ml-course"}],
    }


def apply_aws(cases: list[dict], guardrail_id: str, version: str) -> list[dict]:  # pragma: no cover - needs AWS
    client = aws_client("bedrock-runtime", f"ApplyGuardrail: {len(cases)} requests to guardrail {guardrail_id} (about $0.01)",
                        ["no resources are created"])
    rows = []
    for c in cases:
        content = [{"text": {"text": c["text"], **({"qualifiers": ["guard_content"]} if c.get("context") else {})}}]
        if c.get("context"):
            content = [{"text": {"text": c["context"], "qualifiers": ["grounding_source"]}},
                       {"text": {"text": c["query"], "qualifiers": ["query"]}}] + content
        r = client.apply_guardrail(guardrailIdentifier=guardrail_id, guardrailVersion=version, source=c["source"], content=content)
        rows.append({"id": c["id"], "expected": c["expected"], "bedrock_action": r["action"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--create", action="store_true")
    g.add_argument("--aws", action="store_true")
    g.add_argument("--delete", action="store_true")
    a = ap.parse_args()
    cases = yaml.safe_load(open("config/guardrail_cases.yaml"))
    rows = [apply(c) for c in cases]
    table(rows, ["id", "source", "expected", "action", "correct", "reasons"])
    should_block = [r for r in rows if r["expected"] == "BLOCK"]
    caught = sum(r["action"] == "BLOCK" for r in should_block)
    false_blocks = sum(r["action"] == "BLOCK" and r["expected"] != "BLOCK" for r in rows)
    print(f"\n{sum(r['correct'] for r in rows)}/{len(rows)} correct; blocked {caught}/{len(should_block)} that should be blocked; "
          f"{false_blocks} false blocks")
    for r in rows:
        if not r["correct"]:
            print(f"  missed: {r['id']} - keyword heuristics do not catch this; a managed PROMPT_ATTACK filter (an ML classifier), "
                  "input normalisation and least-privilege tools are the layered defence")
    write_json(out("guardrails.json"), {"cases": rows, "request": guardrail_request()})
    write_json(out("guardrail_request.json"), guardrail_request())
    print("CreateGuardrail request written to output/guardrail_request.json")
    if a.create:
        bedrock = aws_client("bedrock", "Create a Bedrock guardrail (no charge until it is applied)", [guardrail_request()["name"]])
        resp = bedrock.create_guardrail(**guardrail_request())
        write_json(out("aws_guardrail.json"), {"guardrailId": resp["guardrailId"], "version": resp["version"]})
        print(f"created guardrail {resp['guardrailId']} (version {resp['version']}). Run with --aws to compare.")
    if a.aws:
        info = read_json(out("aws_guardrail.json")) if out("aws_guardrail.json").exists() else {}
        gid = os.environ.get("MLA_GUARDRAIL_ID") or info.get("guardrailId") or sys.exit("Run --create first or set MLA_GUARDRAIL_ID.")
        aws_rows = apply_aws(cases, gid, os.environ.get("MLA_GUARDRAIL_VERSION", "DRAFT"))
        table(aws_rows, ["id", "expected", "bedrock_action"])
        write_json(out("guardrails_bedrock.json"), aws_rows)
    if a.delete:
        info = read_json(out("aws_guardrail.json")) if out("aws_guardrail.json").exists() else {}
        if not info:
            print("no guardrail recorded in output/aws_guardrail.json")
            return
        bedrock = aws_client("bedrock", f"DELETE guardrail {info['guardrailId']}", [info["guardrailId"]], destructive=True)
        bedrock.delete_guardrail(guardrailIdentifier=info["guardrailId"])
        out("aws_guardrail.json").unlink()
        print(f"deleted guardrail {info['guardrailId']}")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
