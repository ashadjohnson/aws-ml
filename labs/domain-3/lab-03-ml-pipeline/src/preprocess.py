"""Processing step: split and transform raw data (what preprocess.py does in a SageMaker ProcessingStep)."""
from pathlib import Path

import pandas as pd

from aws_ml_course.datasets import make_churn

FEATURES = ["tenure_months", "monthly_fee", "usage_hours", "support_calls", "age"]


def run(output_dir: Path, seed: int = 3) -> dict:
    df = make_churn(n=6000, seed=seed).drop_duplicates("customer_id").sort_values("signup_date")
    df[FEATURES] = df[FEATURES].fillna(df[FEATURES].median())
    n = len(df)
    splits = {"train": df.iloc[: int(n * 0.7)], "validation": df.iloc[int(n * 0.7): int(n * 0.85)], "test": df.iloc[int(n * 0.85):]}
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part[["churned"] + FEATURES].to_csv(output_dir / f"{name}.csv", index=False)
    return {name: str(output_dir / f"{name}.csv") for name in splits}
