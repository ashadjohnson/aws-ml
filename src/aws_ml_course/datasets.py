"""Deterministic synthetic datasets used by the labs and capstone projects.

Real-world-shaped but fully synthetic, so there is no licensing or PII concern
and every learner gets identical data (seeded RNG). Each generator injects the
data problems the course teaches you to fix: missing values, outliers,
duplicates, class imbalance, label noise, and (optionally) drift.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .configuration import content_root

PLANS = ["basic", "standard", "premium"]
REGIONS = ["us-east", "us-west", "eu-central", "ap-south"]
CHANNELS = ["web", "mobile", "partner"]


def make_churn(n: int = 5000, seed: int = 42, drift: bool = False, dirty: bool = True) -> pd.DataFrame:
    """Subscription churn dataset (binary classification, ~20% positive class).

    ``drift=True`` shifts usage down and support calls up, simulating production
    data drift for the monitoring labs.
    """
    rng = np.random.default_rng(seed)
    tenure = rng.gamma(shape=2.0, scale=12.0, size=n).clip(1, 120).round()
    plan = rng.choice(PLANS, size=n, p=[0.5, 0.35, 0.15])
    monthly_fee = np.select([plan == "basic", plan == "standard"], [19.0, 39.0], 69.0) + rng.normal(0, 2, n)
    usage_hours = rng.lognormal(mean=3.0, sigma=0.5, size=n)
    support_calls = rng.poisson(lam=1.2, size=n)
    region = rng.choice(REGIONS, size=n, p=[0.4, 0.25, 0.2, 0.15])
    channel = rng.choice(CHANNELS, size=n, p=[0.5, 0.4, 0.1])
    age = rng.normal(40, 12, n).clip(18, 85).round()
    if drift:
        usage_hours = usage_hours * 0.7
        support_calls = support_calls + rng.poisson(0.8, n)
    logit = (
        -1.2
        - 0.035 * tenure
        + 0.45 * support_calls
        - 0.025 * usage_hours
        + 0.012 * (monthly_fee - 35)
        + np.where(channel == "partner", 0.5, 0.0)
    )
    prob = 1 / (1 + np.exp(-logit))
    churned = (rng.random(n) < prob).astype(int)
    df = pd.DataFrame(
        {
            "customer_id": [f"C{100000 + i}" for i in range(n)],
            "signup_date": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D"),
            "tenure_months": tenure,
            "plan": plan,
            "monthly_fee": monthly_fee.round(2),
            "usage_hours": usage_hours.round(2),
            "support_calls": support_calls,
            "region": region,
            "channel": channel,
            "age": age,
            "churned": churned,
        }
    )
    if dirty:
        df = inject_quality_issues(df, rng, numeric=["usage_hours", "monthly_fee", "age"], categorical=["region"])
    return df


def inject_quality_issues(
    df: pd.DataFrame, rng: np.random.Generator, numeric: list[str], categorical: list[str]
) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    for col in numeric:
        df.loc[rng.random(n) < 0.04, col] = np.nan  # ~4% missing
    for col in categorical:
        df.loc[rng.random(n) < 0.02, col] = None
    outliers = rng.choice(n, size=max(1, n // 200), replace=False)
    df.loc[outliers, "usage_hours"] = df["usage_hours"].max() * rng.uniform(8, 15, len(outliers))
    duplicates = df.sample(n=max(1, n // 100), random_state=int(rng.integers(0, 1_000_000)))
    return pd.concat([df, duplicates], ignore_index=True)


def make_transactions(n: int = 20000, seed: int = 7, fraud_rate: float = 0.02) -> pd.DataFrame:
    """Card transactions with rare fraud (imbalanced classification)."""
    rng = np.random.default_rng(seed)
    amount = rng.lognormal(3.5, 1.0, n)
    hour = rng.integers(0, 24, n)
    merchant = rng.choice(["grocery", "travel", "electronics", "fuel", "online"], n, p=[0.35, 0.1, 0.1, 0.2, 0.25])
    distance_km = rng.exponential(10, n)
    prior_txn_24h = rng.poisson(3, n)
    score = (
        0.004 * amount
        + 0.08 * np.isin(hour, [0, 1, 2, 3, 4]).astype(float)
        + 0.02 * distance_km
        + 0.6 * (merchant == "electronics")
        + 0.4 * (merchant == "online")
    )
    threshold = np.quantile(score + rng.normal(0, 0.6, n), 1 - fraud_rate)
    is_fraud = ((score + rng.normal(0, 0.6, n)) > threshold).astype(int)
    return pd.DataFrame(
        {
            "transaction_id": np.arange(n),
            "event_time": pd.Timestamp("2025-06-01") + pd.to_timedelta(np.sort(rng.integers(0, 90 * 86400, n)), unit="s"),
            "amount": amount.round(2),
            "hour": hour,
            "merchant_category": merchant,
            "distance_from_home_km": distance_km.round(2),
            "txn_count_24h": prior_txn_24h,
            "is_fraud": is_fraud,
        }
    )


def make_house_prices(n: int = 3000, seed: int = 11) -> pd.DataFrame:
    """Regression dataset."""
    rng = np.random.default_rng(seed)
    sqft = rng.normal(1800, 600, n).clip(400, 6000)
    bedrooms = np.clip(np.round(sqft / 600 + rng.normal(0, 0.7, n)), 1, 7)
    age = rng.integers(0, 100, n)
    distance = rng.exponential(8, n)
    neighborhood = rng.choice(["A", "B", "C", "D"], n, p=[0.2, 0.3, 0.3, 0.2])
    base = {"A": 320, "B": 240, "C": 190, "D": 150}
    price = (
        np.vectorize(base.get)(neighborhood) * sqft
        + 15000 * bedrooms
        - 900 * age
        - 4000 * distance
        + rng.normal(0, 30000, n)
    )
    return pd.DataFrame(
        {"sqft": sqft.round(), "bedrooms": bedrooms, "age_years": age, "distance_to_center_km": distance.round(2),
         "neighborhood": neighborhood, "price": price.round(-2)}
    )


def make_sensor_series(n_devices: int = 20, hours: int = 24 * 14, seed: int = 3) -> pd.DataFrame:
    """Hourly IoT sensor readings with injected anomalies (time series / unsupervised)."""
    rng = np.random.default_rng(seed)
    rows = []
    for device in range(n_devices):
        t = np.arange(hours)
        temp = 60 + 5 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.8, hours) + device * 0.2
        vibration = 0.3 + rng.normal(0, 0.05, hours)
        anomaly = np.zeros(hours, dtype=int)
        for start in rng.choice(hours - 6, size=2, replace=False):
            temp[start:start + 4] += rng.uniform(8, 15)
            vibration[start:start + 4] += rng.uniform(0.3, 0.6)
            anomaly[start:start + 4] = 1
        rows.append(pd.DataFrame({
            "device_id": f"dev-{device:03d}",
            "timestamp": pd.Timestamp("2025-03-01") + pd.to_timedelta(t, unit="h"),
            "temperature_c": temp.round(3),
            "vibration_g": vibration.round(4),
            "is_anomaly": anomaly,
        }))
    return pd.concat(rows, ignore_index=True)


def make_support_documents(seed: int = 5) -> list[dict]:
    """Small internal knowledge base used by the RAG lab (D1-L10-LAB)."""
    docs = [
        ("refund-policy", "Billing", "Refund policy. Customers on any plan can request a full refund within 30 days of purchase. "
         "After 30 days, refunds are prorated for annual plans only. Monthly plans are not refundable after 30 days. "
         "Refunds are issued to the original payment method within 5 to 10 business days."),
        ("plan-upgrade", "Billing", "Upgrading a plan. Upgrades from basic to standard or premium take effect immediately. "
         "The price difference is prorated for the remainder of the billing cycle. Downgrades take effect at the next renewal date."),
        ("password-reset", "Account", "Resetting your password. Use the 'Forgot password' link on the sign-in page. "
         "A reset link valid for 60 minutes is sent to the registered email address. Accounts with single sign-on must reset "
         "the password with their identity provider instead."),
        ("data-export", "Privacy", "Exporting your data. Account owners can export all usage data as CSV or Parquet from "
         "Settings > Privacy > Export. Exports are encrypted and available for download for 7 days. Large exports are emailed "
         "when ready."),
        ("data-deletion", "Privacy", "Deleting your account. Deletion requests are processed within 30 days. Backups containing "
         "personal data are purged within 90 days. Billing records are retained for 7 years to meet tax obligations."),
        ("outage-credits", "Support", "Service credits. If monthly availability falls below 99.9 percent, premium customers "
         "receive a 10 percent service credit, and 25 percent below 99.0 percent. Standard customers receive half of those "
         "credits. Basic plans are not eligible for credits."),
        ("api-limits", "Developer", "API rate limits. Basic plans allow 10 requests per second, standard 50, and premium 200. "
         "Exceeding the limit returns HTTP 429 with a Retry-After header. Use exponential backoff with jitter when retrying."),
        ("sso-setup", "Account", "Configuring single sign-on. Premium plans support SAML 2.0 and OIDC identity providers. "
         "Upload the IdP metadata, map the email attribute, and test with one user before enforcing SSO for the organization."),
    ]
    return [{"doc_id": d, "category": c, "text": t} for d, c, t in docs]


def write_all(output: str | None = None) -> Path:
    target = Path(output) if output else content_root() / "datasets" / "generated"
    target.mkdir(parents=True, exist_ok=True)
    make_churn().to_csv(target / "churn.csv", index=False)
    make_churn(seed=43, drift=True, dirty=False).to_csv(target / "churn_drifted.csv", index=False)
    make_transactions().to_csv(target / "transactions.csv", index=False)
    make_house_prices().to_csv(target / "house_prices.csv", index=False)
    make_sensor_series().to_csv(target / "sensors.csv", index=False)
    pd.DataFrame(make_support_documents()).to_json(target / "support_docs.jsonl", orient="records", lines=True)
    return target
