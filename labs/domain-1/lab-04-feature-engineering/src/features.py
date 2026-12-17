"""Reusable feature engineering for the churn data (imported by the other scripts).

Exercises from lesson D1-L05:
  1. Swap StandardScaler for RobustScaler in build_preprocessor() and compare AUC.
  2. Replace OneHotEncoder for "region" with sklearn.preprocessing.TargetEncoder (cross-fitted).
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from aws_ml_course.datasets import make_churn

RAW_NUMERIC = ["tenure_months", "monthly_fee", "usage_hours", "support_calls", "age"]
ENGINEERED = ["fee_per_usage_hour", "calls_per_tenure_month", "signup_month_sin", "signup_month_cos", "log_usage"]
CATEGORICAL = ["plan", "region", "channel"]


def load(seed: int = 42) -> pd.DataFrame:
    df = make_churn(n=6000, seed=seed)
    return df.drop_duplicates("customer_id").reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["fee_per_usage_hour"] = out["monthly_fee"] / out["usage_hours"].clip(lower=1)
    out["calls_per_tenure_month"] = out["support_calls"] / out["tenure_months"].clip(lower=1)
    month = out["signup_date"].dt.month
    out["signup_month_sin"] = np.sin(2 * np.pi * month / 12)
    out["signup_month_cos"] = np.cos(2 * np.pi * month / 12)
    out["log_usage"] = np.log1p(out["usage_hours"])
    out["age_group"] = pd.cut(out["age"], [0, 29, 49, 200], labels=["under_30", "30_49", "50_plus"]).astype("string")
    return out


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                        OneHotEncoder(handle_unknown="ignore"))
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])


def time_split(df: pd.DataFrame, frac: float = 0.8):
    cutoff = df["signup_date"].quantile(frac)
    return df[df.signup_date <= cutoff], df[df.signup_date > cutoff]
