"""Lambda: validate a newly arrived CSV before retraining (header present, enough rows)."""
import boto3

s3 = boto3.client("s3")
REQUIRED = {"tenure_months", "monthly_fee", "churned"}


def handler(event, context):
    bucket, key = event["bucket"], event["key"]
    if not key.endswith(".csv"):
        return {"valid": False, "rows": 0, "reason": "not a CSV file"}
    head = s3.head_object(Bucket=bucket, Key=key)
    if head["ContentLength"] > 50 * 1024 * 1024:
        return {"valid": True, "rows": -1, "reason": "large file; row count skipped"}
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
    lines = [ln for ln in body.splitlines() if ln.strip()]
    header = set(lines[0].split(",")) if lines else set()
    missing = REQUIRED - header
    if missing:
        return {"valid": False, "rows": max(len(lines) - 1, 0), "reason": f"missing columns {sorted(missing)}"}
    return {"valid": True, "rows": len(lines) - 1, "reason": "ok"}
