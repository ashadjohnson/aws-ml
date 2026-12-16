"""Step 3: upload all three formats to S3 under lesson01/.

    python upload.py --bucket <your-lab-bucket>

Uses boto3's managed transfer, which switches to parallel multipart upload above the threshold.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig

from _paths import CSV_PATH, JSON_PATH, PARQUET_DIR, S3_PREFIX

TRANSFER = TransferConfig(
    multipart_threshold=16 * 1024 * 1024,  # files above 16 MB go multipart
    multipart_chunksize=16 * 1024 * 1024,
    max_concurrency=8,
)
EXTRA = {"ServerSideEncryption": "AES256"}  # SSE-S3; the bootstrap bucket also enforces this by default


def plan_uploads(prefix: str = S3_PREFIX) -> list[tuple[Path, str]]:
    """Return (local_path, s3_key) pairs. Each format gets its own prefix = its own Athena table."""
    pairs = [
        (CSV_PATH, f"{prefix}/csv/events.csv"),
        (JSON_PATH, f"{prefix}/json/events.jsonl"),
    ]
    for f in sorted(PARQUET_DIR.rglob("*.parquet")):
        rel = f.relative_to(PARQUET_DIR).as_posix()  # event_date=2026-01-01/xxxx.parquet
        pairs.append((f, f"{prefix}/parquet/{rel}"))
    return pairs


def upload(bucket: str, s3=None, prefix: str = S3_PREFIX) -> int:
    s3 = s3 or boto3.client("s3")
    pairs = plan_uploads(prefix)
    for local, key in pairs:
        s3.upload_file(str(local), bucket, key, ExtraArgs=EXTRA, Config=TRANSFER)
    return len(pairs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bucket", required=True)
    args = ap.parse_args()
    n = upload(args.bucket)
    print(f"uploaded {n} objects to s3://{args.bucket}/{S3_PREFIX}/")


if __name__ == "__main__":
    main()
