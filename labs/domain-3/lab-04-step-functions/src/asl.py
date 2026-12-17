"""Shared helpers: load an ASL template and fill ${placeholders} with local dummy values."""
import json
import re
from pathlib import Path

LOCAL_VALUES = {
    "validate_function_arn": "arn:aws:lambda:us-east-1:111122223333:function:mla-validate",
    "training_image": "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1",
    "training_role_arn": "arn:aws:iam::111122223333:role/mla-sagemaker",
    "bucket": "mla-local-bucket",
    "topic_arn": "arn:aws:sns:us-east-1:111122223333:mla-alerts",
}


def load(path: str | Path, values: dict | None = None) -> dict:
    text = Path(path).read_text()
    vals = LOCAL_VALUES | (values or {})
    missing = set(re.findall(r"\$\{(\w+)\}", text)) - set(vals)
    if missing:
        raise SystemExit(f"unfilled placeholders: {sorted(missing)}")
    return json.loads(re.sub(r"\$\{(\w+)\}", lambda m: vals[m.group(1)], text))
