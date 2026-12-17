"""Ingestion validator: an AWS Lambda handler triggered by S3 Object Created events on raw/.

Valid files are copied to validated/, invalid ones to quarantine/ with a reason file. The same handler
runs in AWS (boto3 S3 client) and locally (LocalS3 over output/s3/), so it is tested before deployment.
  python src/lambda_validate.py            # replay S3 events for every raw file locally
"""
import json
import sys
from pathlib import Path

REQUIRED = {"transaction_id": int, "event_time": str, "amount": (int, float), "hour": int, "merchant_category": str,
            "distance_from_home_km": (int, float), "txn_count_24h": int, "is_fraud": int}


def check_lines(text: str) -> tuple[bool, str, int]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    for i, line in enumerate(lines, 1):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            return False, f"line {i}: invalid JSON ({exc.msg})", len(lines)
        missing = [k for k in REQUIRED if k not in rec]
        if missing:
            return False, f"line {i}: missing fields {missing}", len(lines)
        wrong = [k for k, t in REQUIRED.items() if not isinstance(rec[k], t)]
        if wrong:
            return False, f"line {i}: wrong types for {wrong}", len(lines)
        if rec["amount"] < 0 or not 0 <= rec["hour"] <= 23 or rec["is_fraud"] not in (0, 1):
            return False, f"line {i}: value out of range", len(lines)
    return True, "ok", len(lines)


def handler(event, context=None, s3=None):
    if s3 is None:
        import boto3
        s3 = boto3.client("s3")
    results = []
    for record in event["Records"]:
        bucket = record["s3"]["bucket"]["name"]
        key = record["s3"]["object"]["key"]
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
        ok, reason, n = check_lines(body)
        target = key.replace("raw/", "validated/" if ok else "quarantine/", 1)
        s3.put_object(Bucket=bucket, Key=target, Body=body.encode())
        if not ok:
            s3.put_object(Bucket=bucket, Key=target + ".reason.txt", Body=reason.encode())
        print(json.dumps({"key": key, "valid": ok, "records": n, "reason": reason, "target": target}))
        results.append({"key": key, "valid": ok, "records": n, "reason": reason})
    return {"processed": len(results), "results": results}


class _Body:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data


class LocalS3:
    """The two S3 calls the handler uses, backed by output/s3/<bucket>/<key>."""

    def __init__(self, root: Path):
        self.root = root

    def get_object(self, Bucket, Key):
        return {"Body": _Body((self.root / Bucket / Key).read_bytes())}

    def put_object(self, Bucket, Key, Body):
        path = self.root / Bucket / Key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Body)


def main():
    root = Path("output/s3")
    bucket = "local-bucket"
    keys = sorted(p.relative_to(root / bucket).as_posix() for p in (root / bucket / "raw").rglob("*.jsonl"))
    event = {"Records": [{"s3": {"bucket": {"name": bucket}, "object": {"key": k}}} for k in keys]}
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = handler(event, None, LocalS3(root))
    bad = [r for r in result["results"] if not r["valid"]]
    print(f"processed {result['processed']} files: {result['processed'] - len(bad)} validated, {len(bad)} quarantined")
    for r in bad:
        print(f"  quarantined {r['key']}: {r['reason']}")
    Path("output/ingestion_report.json").write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
