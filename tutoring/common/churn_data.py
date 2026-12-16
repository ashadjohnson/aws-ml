"""Synthetic data generator for the course's churn-prediction storyline.

The fictional company "StreamCo" sells a subscription product. Every project in
the course uses data produced here, so results are reproducible and free.

Two datasets:

* ``generate_events``    - a clickstream / billing event log (one row per event).
                           Used in Lesson 1 (formats, storage, Athena) and
                           Lessons 2-5 (streaming, catalog, transformation).
* ``generate_customers`` - one row per customer with a ``churned`` label.
                           Used from Lesson 4 / Project 2 onward.

The data is deliberately imperfect when ``dirty=True``: missing values,
duplicate rows, outliers and class imbalance, so that the data-quality lessons
have real problems to detect and fix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_TYPES = ["login", "page_view", "video_play", "support_ticket", "payment", "plan_change"]
EVENT_WEIGHTS = [0.25, 0.35, 0.30, 0.03, 0.05, 0.02]
PLANS = ["basic", "standard", "premium"]
REGIONS = ["us-east", "us-west", "eu-west", "eu-central", "ap-south"]
DEVICES = ["web", "ios", "android", "tv"]
PLAN_PRICE = {"basic": 7.99, "standard": 13.99, "premium": 19.99}


def generate_events(
    n_rows: int = 1_000_000,
    n_customers: int = 20_000,
    start: str = "2026-01-01",
    days: int = 90,
    seed: int = 42,
    dirty: bool = True,
) -> pd.DataFrame:
    """Return a DataFrame of subscription events.

    Columns: event_id, customer_id, event_ts (UTC), event_date (YYYY-MM-DD string),
    event_type, plan, region, device, session_minutes, amount_usd.
    """
    rng = np.random.default_rng(seed)

    customer_ids = rng.integers(100_000, 100_000 + n_customers, size=n_rows)
    # Each customer has a stable plan / region so joins and aggregations make sense.
    cust_plan = rng.choice(PLANS, size=n_customers, p=[0.5, 0.35, 0.15])
    cust_region = rng.choice(REGIONS, size=n_customers)
    idx = customer_ids - 100_000

    start_ts = pd.Timestamp(start, tz="UTC")
    offsets = rng.integers(0, days * 24 * 3600, size=n_rows)
    event_ts = start_ts + pd.to_timedelta(offsets, unit="s")

    event_type = rng.choice(EVENT_TYPES, size=n_rows, p=EVENT_WEIGHTS)
    plan = cust_plan[idx]

    # Session length: log-normal, only meaningful for engagement events.
    session = np.round(rng.lognormal(mean=2.5, sigma=0.8, size=n_rows), 2)
    session = np.where(np.isin(event_type, ["login", "page_view", "video_play"]), session, 0.0)

    amount = np.where(event_type == "payment", pd.Series(plan).map(PLAN_PRICE).to_numpy(), 0.0)

    df = pd.DataFrame(
        {
            "event_id": np.arange(n_rows, dtype=np.int64),
            "customer_id": customer_ids.astype(np.int64),
            "event_ts": event_ts,
            "event_type": event_type,
            "plan": plan,
            "region": cust_region[idx],
            "device": rng.choice(DEVICES, size=n_rows, p=[0.4, 0.25, 0.25, 0.1]),
            "session_minutes": session,
            "amount_usd": amount,
        }
    ).sort_values("event_ts", kind="stable", ignore_index=True)
    df["event_date"] = df["event_ts"].dt.strftime("%Y-%m-%d")

    if dirty:
        df = _make_dirty(df, rng)
    return df


def _make_dirty(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n = len(df)
    # ~1% missing device, ~0.5% missing session_minutes
    df.loc[rng.random(n) < 0.01, "device"] = None
    df.loc[rng.random(n) < 0.005, "session_minutes"] = np.nan
    # ~0.05% absurd outliers (client clock bugs): sessions of 10k+ minutes
    outliers = rng.random(n) < 0.0005
    df.loc[outliers, "session_minutes"] = rng.uniform(10_000, 50_000, outliers.sum()).round(2)
    # ~0.2% exact duplicate rows (at-least-once delivery from the producer)
    dupes = df.sample(frac=0.002, random_state=int(rng.integers(0, 2**31)))
    return pd.concat([df, dupes], ignore_index=True)


def generate_customers(n_customers: int = 20_000, seed: int = 42, dirty: bool = True) -> pd.DataFrame:
    """Return one row per customer with engagement features and a churn label (~12% positive)."""
    rng = np.random.default_rng(seed)
    plan = rng.choice(PLANS, size=n_customers, p=[0.5, 0.35, 0.15])
    tenure = rng.integers(1, 60, size=n_customers)
    sessions = rng.poisson(lam=20, size=n_customers)
    minutes = np.round(rng.gamma(shape=2.0, scale=180.0, size=n_customers), 1)
    tickets = rng.poisson(lam=0.4, size=n_customers)
    failed_pay = rng.binomial(n=3, p=0.05, size=n_customers)
    price = pd.Series(plan).map(PLAN_PRICE).to_numpy()

    # Ground-truth churn propensity: low engagement, short tenure, tickets and failed payments raise risk.
    logit = (
        -2.2
        - 0.04 * sessions
        - 0.002 * minutes
        - 0.03 * tenure
        + 0.6 * tickets
        + 1.1 * failed_pay
        + 0.05 * (price - 10)
        + rng.normal(0, 0.5, n_customers)
    )
    churned = rng.random(n_customers) < 1 / (1 + np.exp(-logit))

    df = pd.DataFrame(
        {
            "customer_id": np.arange(100_000, 100_000 + n_customers, dtype=np.int64),
            "plan": plan,
            "region": rng.choice(REGIONS, size=n_customers),
            "tenure_months": tenure,
            "sessions_30d": sessions,
            "minutes_30d": minutes,
            "support_tickets_90d": tickets,
            "failed_payments_90d": failed_pay,
            "monthly_price_usd": price,
            "churned": churned.astype(int),
        }
    )
    if dirty:
        n = len(df)
        df.loc[rng.random(n) < 0.03, "minutes_30d"] = np.nan
        df.loc[rng.random(n) < 0.01, "region"] = None
        df = pd.concat([df, df.sample(frac=0.005, random_state=seed)], ignore_index=True)
    return df
