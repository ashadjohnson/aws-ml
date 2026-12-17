"""Land 90 days of raw card-transaction events as daily JSON Lines files (the "raw" zone),
plus two broken deliveries that the ingestion validator must quarantine."""
import json

import numpy as np
import pandas as pd

from aws_ml_course.datasets import make_transactions
from aws_ml_course.labkit import out

BUCKET = "local-bucket"


def main():
    df = make_transactions(20000, seed=7)
    df["event_date"] = df["event_time"].dt.strftime("%Y-%m-%d")
    raw = out("s3", BUCKET, "raw")
    rng = np.random.default_rng(1)
    dup = df.sample(150, random_state=2)                       # at-least-once delivery: duplicates
    df = pd.concat([df, dup])
    files = 0
    for day, part in df.groupby("event_date"):
        rows = part.drop(columns=["event_date"]).assign(event_time=lambda d: d.event_time.dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
        path = raw / f"dt={day}" / "events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows.to_dict("records")))
        files += 1
    # Broken delivery 1: truncated JSON (a producer crashed mid-write)
    bad1 = raw / "dt=2025-08-30" / "events-partial.jsonl"
    bad1.parent.mkdir(parents=True, exist_ok=True)
    good = {"transaction_id": 99001, "event_time": "2025-08-30T03:00:00Z", "amount": 12.5, "hour": 3,
            "merchant_category": "fuel", "distance_from_home_km": 2.0, "txn_count_24h": 1, "is_fraud": 0}
    bad1.write_text(json.dumps(good) + '\n{"transaction_id": 99002, "amou')
    # Broken delivery 2: schema drift (renamed column, negative amounts)
    bad2 = raw / "dt=2025-08-30" / "events-v2.jsonl"
    rows = [{"txn_id": 99100 + i, "event_time": "2025-08-30T10:00:00Z", "amount": float(-rng.integers(1, 50)), "hour": 10,
             "merchant_category": "grocery", "distance_from_home_km": 1.0, "txn_count_24h": 1, "is_fraud": 0} for i in range(20)]
    bad2.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"landed {files} daily files ({len(df)} events incl. 150 duplicates) + 2 broken files under output/s3/{BUCKET}/raw/")


if __name__ == "__main__":
    main()
