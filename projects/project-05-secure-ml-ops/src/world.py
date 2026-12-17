"""A year of card traffic for the fraud endpoint, with two kinds of change:
- data drift: online merchants grow from 25% to ~55% of traffic from month 4 (the inputs change);
- concept drift: from month 6 fraudsters move from large electronics purchases to small, far-from-home travel
  and fuel purchases (the relationship between inputs and fraud changes).
Month 0 is the training month of the deployed model."""
import numpy as np
import pandas as pd

MERCHANTS = ["electronics", "fuel", "grocery", "online", "travel"]
FEATURES = ["log_amount", "is_night", "distance_km", "far_from_home", "txn_count_24h", *[f"merchant_{m}" for m in MERCHANTS]]


def month(m: int, n: int = 15000) -> pd.DataFrame:
    rng = np.random.default_rng(1000 + m)
    online = 0.25 + 0.30 * min(max(m - 3, 0), 4) / 4
    rest = (1 - online) / (1 - 0.25)
    p = np.array([0.10, 0.20, 0.35, 0.0, 0.10]) * rest
    p[3] = online
    merchant = rng.choice(MERCHANTS, n, p=p / p.sum())
    amount = rng.lognormal(3.5 + 0.15 * (merchant == "online"), 1.0, n)
    hour = rng.integers(0, 24, n)
    distance = rng.exponential(10, n)
    txn = rng.poisson(3, n)
    night = np.isin(hour, [0, 1, 2, 3, 4])
    shift = min(max(m - 5, 0), 3) / 3                 # 0 before month 6, 1 from month 8
    old = 0.004 * amount + 0.9 * (merchant == "electronics") + 0.5 * (merchant == "online") + 0.6 * night + 0.02 * distance
    new = 1.2 * (merchant == "travel") + 0.9 * (merchant == "fuel") + 0.05 * distance + 0.25 * txn - 0.002 * amount + 0.3 * night
    score = (1 - shift) * old + shift * new + rng.normal(0, 0.5, n)
    y = (score > np.quantile(score, 0.98)).astype(int)
    df = pd.DataFrame({"log_amount": np.log1p(amount).round(5), "is_night": night.astype(int), "distance_km": distance.clip(max=500),
                       "far_from_home": (distance > 50).astype(int), "txn_count_24h": txn})
    for mm in MERCHANTS:
        df[f"merchant_{mm}"] = (merchant == mm).astype(int)
    df["is_fraud"] = y
    return df
