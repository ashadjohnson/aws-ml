"""A mini IAM policy evaluator: explicit deny > allow > implicit deny, with permission boundaries.

Simplified from the real evaluation logic (single account, no SCPs or session policies):
  1. Any matching Deny in any applicable policy        -> ExplicitDeny
  2. Allowed by an identity policy or a resource policy -> candidate Allow
  3. If a permission boundary is attached, it must also allow (identity-based grants only)
  4. Otherwise                                         -> ImplicitDeny
Actions match case-insensitively with * and ? wildcards; resources match case-sensitively.
Condition operators: StringEquals, StringNotEquals, StringLike, StringNotLike, Bool, ArnLike, Null.
"""
import json
import re
import sys
from pathlib import Path

import yaml

from aws_ml_course.labkit import table, write_json


def as_list(v):
    return v if isinstance(v, list) else [v] if v is not None else []


def wildcard(pattern: str, value: str, case_sensitive: bool = True) -> bool:
    rx = "^" + re.escape(pattern).replace(r"\*", ".*").replace(r"\?", ".") + "$"
    return re.match(rx, value, 0 if case_sensitive else re.IGNORECASE) is not None


def condition_ok(cond: dict, context: dict) -> bool:
    ctx = {k.lower(): v for k, v in context.items()}
    for op, block in cond.items():
        for key, expected in block.items():
            actual = ctx.get(key.lower())
            exp = [str(e) for e in as_list(expected)]
            if op == "Null":
                if (actual is None) != (str(expected).lower() == "true"):
                    return False
                continue
            if op in ("StringNotEquals", "StringNotLike"):
                like = op == "StringNotLike"
                if actual is not None and any(wildcard(e, str(actual)) if like else e == str(actual) for e in exp):
                    return False
                continue                     # a missing key satisfies a negated operator
            if actual is None:
                return False
            if op == "StringEquals" and str(actual) not in exp:
                return False
            if op in ("StringLike", "ArnLike") and not any(wildcard(e, str(actual)) for e in exp):
                return False
            if op == "Bool" and str(actual).lower() not in [e.lower() for e in exp]:
                return False
    return True


def statement_matches(st: dict, req: dict) -> bool:
    action, resource = req["action"], req["resource"]
    if "Action" in st and not any(wildcard(a, action, case_sensitive=False) for a in as_list(st["Action"])):
        return False
    if "NotAction" in st and any(wildcard(a, action, case_sensitive=False) for a in as_list(st["NotAction"])):
        return False
    if "Resource" in st and not any(wildcard(r, resource) for r in as_list(st["Resource"])):
        return False
    return condition_ok(st.get("Condition", {}), req.get("context", {}))


def principal_matches(st: dict, principal: str) -> bool:
    p = st.get("Principal")
    if p == "*":
        return True
    if isinstance(p, dict):
        aws = as_list(p.get("AWS"))
        return "*" in aws or principal in aws or any(principal.startswith(a.replace(":root", ":")) for a in aws if a.endswith(":root"))
    return False


def effects(policy: dict, req: dict, principal: str | None = None) -> set[str]:
    found = set()
    for st in as_list(policy.get("Statement")):
        if principal is not None and not principal_matches(st, principal):
            continue
        if statement_matches(st, req):
            found.add(st["Effect"])
    return found


def decide(identity: list[dict], req: dict, boundary: dict | None = None, resource_policy: dict | None = None,
           principal: str = "arn:aws:iam::111122223333:role/mla-sagemaker-training") -> tuple[str, str]:
    id_eff = set().union(*(effects(p, req) for p in identity)) if identity else set()
    b_eff = effects(boundary, req) if boundary else set()
    r_eff = effects(resource_policy, req, principal) if resource_policy else set()
    if "Deny" in id_eff | b_eff | r_eff:
        where = "identity" if "Deny" in id_eff else "boundary" if "Deny" in b_eff else "resource policy"
        return "ExplicitDeny", f"explicit Deny in the {where}"
    if "Allow" in r_eff:
        return "Allow", "allowed by the resource policy"
    if "Allow" in id_eff:
        if boundary is not None and "Allow" not in b_eff:
            return "ImplicitDeny", "identity allows it, but the permission boundary does not"
        return "Allow", "allowed by the identity policy" + (" and within the boundary" if boundary else "")
    return "ImplicitDeny", "no statement allows it"


def load(name: str) -> dict:
    return json.loads(Path("policies", f"{name}.json").read_text())


def main():
    questions = yaml.safe_load(Path("questions.yaml").read_text())
    rows, results, wrong = [], [], 0
    for q in questions:
        principal = "anonymous" if q.get("principal") == "anonymous" else "arn:aws:iam::111122223333:role/mla-sagemaker-training"
        decision, why = decide([load(n) for n in q.get("identity", [])], q["request"],
                               load(q["boundary"]) if q.get("boundary") else None,
                               load(q["resource_policy"]) if q.get("resource_policy") else None, principal)
        ok = decision == q["expected"]
        wrong += not ok
        results.append({"id": q["id"], "ask": q["ask"], "decision": decision, "reason": why, "expected": q["expected"], "correct": ok})
        rows.append({"id": q["id"], "decision": decision, "ok": "yes" if ok else "NO", "reason": why})
        print(f"{q['id']}: {q['ask']}")
    print()
    table(rows, ["id", "decision", "ok", "reason"])
    write_json("output/evaluations.json", results)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
