"""Monthly data batches and the feature transform shared by the pipeline, the CI unit tests and the AWS pipeline."""
import hashlib

import numpy as np
import pandas as pd

from aws_ml_course.datasets import make_transactions

RAW_SCHEMA = {"transaction_id": "int", "event_time": "datetime", "amount": "float", "hour": "int",
              "merchant_category": "str", "distance_from_home_km": "float", "txn_count_24h": "int", "is_fraud": "int"}
MERCHANTS = ["electronics", "fuel", "grocery", "online", "travel"]
FEATURES = ["log_amount", "is_night", "distance_km", "far_from_home", "txn_count_24h",
            *[f"merchant_{m}" for m in MERCHANTS]]


def make_month(month: int, inject: str = "none") -> pd.DataFrame:
    """One month of raw transactions. inject: none | drift | label_bug | schema."""
    df = make_transactions(12000, seed=100 + month)
    df["event_time"] = df["event_time"] - pd.Timestamp("2025-06-01") + pd.Timestamp("2025-01-01") + pd.DateOffset(months=month)
    if inject == "drift":                      # a new online marketplace partner: bigger, more online, further away
        rng = np.random.default_rng(month)
        idx = rng.random(len(df)) < 0.45
        df.loc[idx, "merchant_category"] = "online"
        df["amount"] = (df["amount"] * 1.8).round(2)
        df["distance_from_home_km"] = (df["distance_from_home_km"] * 2.5).round(2)
    elif inject == "label_bug":                # an upstream join bug: labels shuffled against the rows
        df["is_fraud"] = np.random.default_rng(month).permutation(df["is_fraud"].to_numpy())
    elif inject == "schema":                   # a producer renamed a column
        df = df.rename(columns={"distance_from_home_km": "distance_km_home"})
    return df


def check_schema(df: pd.DataFrame) -> list[str]:
    problems = [f"missing column {c}" for c in RAW_SCHEMA if c not in df.columns]
    problems += [f"unexpected column {c}" for c in df.columns if c not in RAW_SCHEMA]
    if not problems:
        nulls = df[list(RAW_SCHEMA)].isna().sum()
        problems += [f"{c} has {n} nulls" for c, n in nulls.items() if n]
        if (df["amount"] <= 0).any():
            problems.append("non-positive amounts")
        unknown = set(df["merchant_category"]) - set(MERCHANTS)
        if unknown:
            problems.append(f"unknown merchant categories {sorted(unknown)}")
    return problems


def features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    f["log_amount"] = np.log1p(df["amount"]).round(5)
    f["is_night"] = df["hour"].isin([0, 1, 2, 3, 4]).astype(int)
    f["distance_km"] = df["distance_from_home_km"].clip(upper=500)
    f["far_from_home"] = (df["distance_from_home_km"] > 50).astype(int)
    f["txn_count_24h"] = df["txn_count_24h"]
    for m in MERCHANTS:
        f[f"merchant_{m}"] = (df["merchant_category"] == m).astype(int)
    return f[FEATURES]


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index with quantile bins from the reference distribution."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                         # binary / low-cardinality feature: compare category shares
        cats = np.union1d(np.unique(expected), np.unique(actual))
        e = np.array([(expected == c).mean() for c in cats])
        a = np.array([(actual == c).mean() for c in cats])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        e = np.histogram(expected, edges)[0] / len(expected)
        a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def frame_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:16]
