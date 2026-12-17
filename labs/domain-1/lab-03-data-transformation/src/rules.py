"""Declarative data-quality rules, in the spirit of AWS Glue Data Quality (DQDL) / Deequ.

Each rule returns (passed, observed). The DQDL equivalents are shown in comments.
"""
from dataclasses import dataclass
from typing import Callable

import pandas as pd

ALLOWED_REGIONS = {"us-east", "us-west", "eu-central", "ap-south", "unknown"}
ALLOWED_PLANS = {"basic", "standard", "premium"}


@dataclass
class Rule:
    name: str
    dqdl: str
    check: Callable[[pd.DataFrame], tuple[bool, object]]


def completeness(col, minimum):
    return lambda df: ((v := 1 - df[col].isna().mean()) >= minimum, round(float(v), 4))


def unique(col):
    return lambda df: ((d := int(df[col].duplicated().sum())) == 0, d)


def allowed(col, values):
    return lambda df: ((bad := int((~df[col].dropna().isin(values)).sum())) == 0, bad)


def between(col, lo, hi):
    return lambda df: ((bad := int(((df[col] < lo) | (df[col] > hi)).sum())) == 0, bad)


RULES = [
    Rule("customer_id unique", 'IsUnique "customer_id"', unique("customer_id")),
    Rule("usage_hours complete", 'Completeness "usage_hours" >= 0.99', completeness("usage_hours", 0.99)),
    Rule("monthly_fee complete", 'Completeness "monthly_fee" >= 0.99', completeness("monthly_fee", 0.99)),
    Rule("age complete", 'Completeness "age" >= 0.99', completeness("age", 0.99)),
    Rule("region complete", 'Completeness "region" >= 0.99', completeness("region", 0.99)),
    Rule("region allowed values", 'ColumnValues "region" in [...]', allowed("region", ALLOWED_REGIONS)),
    Rule("plan allowed values", 'ColumnValues "plan" in [...]', allowed("plan", ALLOWED_PLANS)),
    Rule("monthly_fee >= 0", 'ColumnValues "monthly_fee" >= 0', between("monthly_fee", 0, 1000)),
    Rule("age between 18 and 100", 'ColumnValues "age" between 17 and 101', between("age", 18, 100)),
    Rule("churned is binary", 'ColumnValues "churned" in [0, 1]', allowed("churned", {0, 1})),
]


def evaluate(df: pd.DataFrame) -> list[dict]:
    return [{"rule": r.name, "dqdl": r.dqdl, "passed": bool(p), "observed": o}
            for r in RULES for p, o in [r.check(df)]]
