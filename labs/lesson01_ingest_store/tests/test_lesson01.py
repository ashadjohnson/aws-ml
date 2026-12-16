"""Offline tests for the Lesson 1 lab. No AWS account needed:  pytest labs/lesson01_ingest_store"""
from __future__ import annotations

import sys
from pathlib import Path

import boto3
import pandas as pd
import pyarrow.parquet as pq
import pytest
from moto import mock_aws

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))

import _paths  # noqa: E402
import athena_compare  # noqa: E402
import convert  # noqa: E402
import upload  # noqa: E402
from common.churn_data import generate_events  # noqa: E402


@pytest.fixture()
def lab_data(tmp_path, monkeypatch):
    """Generate a small dataset into a temp dir and point every module's paths at it."""
    paths = {
        "CSV_PATH": tmp_path / "raw" / "events.csv",
        "JSON_PATH": tmp_path / "raw" / "events.jsonl",
        "PARQUET_DIR": tmp_path / "parquet",
    }
    for mod in (_paths, convert, upload):
        for k, v in paths.items():
            if hasattr(mod, k):
                monkeypatch.setattr(mod, k, v)
    df = generate_events(n_rows=5_000, n_customers=200, days=10)
    paths["CSV_PATH"].parent.mkdir(parents=True)
    df.to_csv(paths["CSV_PATH"], index=False)
    df.to_json(paths["JSON_PATH"], orient="records", lines=True, date_format="iso")
    return df, paths


def test_generator_is_deterministic_and_dirty():
    a = generate_events(n_rows=2_000, n_customers=100)
    b = generate_events(n_rows=2_000, n_customers=100)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) > 2_000                       # duplicates were appended
    assert a.duplicated().sum() > 0
    assert a["device"].isna().any()


def test_parquet_roundtrip_and_partitions(lab_data):
    df, paths = lab_data
    convert.write_parquet(convert.load_csv(paths["CSV_PATH"]), paths["PARQUET_DIR"])
    parts = sorted(p.name for p in paths["PARQUET_DIR"].glob("event_date=*"))
    assert parts and parts[0] == "event_date=2026-01-01"
    back = pq.read_table(paths["PARQUET_DIR"]).to_pandas()
    assert len(back) == len(df)
    assert str(back["event_ts"].dtype).startswith("datetime64[ms, UTC]")


def test_upload_keys_and_encryption(lab_data):
    _, paths = lab_data
    convert.write_parquet(convert.load_csv(paths["CSV_PATH"]), paths["PARQUET_DIR"])
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="lab")
        n = upload.upload("lab", s3=s3)
        keys = [o["Key"] for o in s3.list_objects_v2(Bucket="lab")["Contents"]]
        assert len(keys) == n
        assert "lesson01/csv/events.csv" in keys
        assert any(k.startswith("lesson01/parquet/event_date=") for k in keys)
        head = s3.head_object(Bucket="lab", Key="lesson01/csv/events.csv")
        assert head["ServerSideEncryption"] == "AES256"


def test_parquet_ddl_uses_partition_projection():
    ddl = athena_compare.ddl_statements("db", "bkt")["parquet"][0]
    assert "projection.enabled'='true" in ddl
    assert "s3://bkt/lesson01/parquet/event_date=${event_date}/" in ddl
    assert "STORED AS PARQUET" in ddl
