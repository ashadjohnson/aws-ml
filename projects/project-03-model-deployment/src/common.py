"""Shared paths and constants for capstone P3 (model deployment)."""
import json
from pathlib import Path

P2 = Path("../project-02-model-development")
MODEL_DIR = Path("output/model")          # what SageMaker extracts from model.tar.gz into /opt/ml/model
FEATURES = ["log_amount", "is_night", "distance_km", "far_from_home", "txn_count_24h", "merchant_electronics",
            "merchant_fuel", "merchant_grocery", "merchant_online", "merchant_travel"]

# Approximate on-demand prices (us-east-1, USD). Check https://aws.amazon.com/sagemaker/pricing/ before deciding.
PRICE = {
    "ml.m5.large_hour": 0.115,          # real-time, async and batch transform instance hour
    "ml.c5.large_hour": 0.102,
    "serverless_gb_second": 0.0000200,  # serverless compute per GB-second of memory configured
    "serverless_gb_processed": 0.016,   # data in + out
    "s3_gb_month": 0.023,
}
HOURS_PER_MONTH = 730


def test_rows(n: int | None = None):
    """Feature rows (no label) from P2's test split, as a DataFrame."""
    import pandas as pd

    df = pd.read_csv(P2 / "output/data/test.csv", header=None, names=["is_fraud", *FEATURES])
    return (df if n is None else df.head(n))


def config() -> dict:
    return json.loads((MODEL_DIR / "inference_config.json").read_text())
