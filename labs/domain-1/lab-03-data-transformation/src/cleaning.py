"""Reusable cleaning with fit/apply separation (statistics come only from training data)."""
import numpy as np
import pandas as pd

NUMERIC = ["usage_hours", "monthly_fee", "age"]


def iqr_bounds(s: pd.Series, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = s.quantile([0.25, 0.75])
    return float(q1 - k * (q3 - q1)), float(q3 + k * (q3 - q1))


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless fixes that need no statistics."""
    df = df.copy()
    df["region"] = df["region"].astype("string").str.strip().str.lower()
    df["monthly_fee"] = df["monthly_fee"].abs()                       # known sign bug upstream
    df.loc[(df["age"] < 18) | (df["age"] > 100), "age"] = np.nan      # impossible -> missing
    df = df.drop_duplicates()
    return df.sort_values("signup_date").drop_duplicates("customer_id", keep="last")


def fit(train: pd.DataFrame) -> dict:
    train = standardize(train)
    stats = {f"{c}_median": float(train[c].median()) for c in NUMERIC}
    stats["log_usage_bounds"] = iqr_bounds(np.log1p(train["usage_hours"].dropna()))
    stats["fitted_rows"] = int(len(train))
    stats["fitted_until"] = str(train["signup_date"].max())
    return stats


def apply(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    df = standardize(df)
    for c in NUMERIC:
        df[f"{c}_was_missing"] = df[c].isna().astype(int)
        df[c] = df[c].fillna(stats[f"{c}_median"])
    lo, hi = stats["log_usage_bounds"]
    df["usage_hours"] = np.expm1(np.log1p(df["usage_hours"]).clip(lo, hi)).round(2)
    df["region"] = df["region"].fillna("unknown")
    return df
