"""SageMaker Processing script (scikit-learn 1.2 container, Python 3.8): raw monthly CSV -> time-ordered
train/validation/test CSVs, label first, no header. Must produce exactly the features of src/features.py;
tests/test_p4_container.py checks that."""
import glob
import os

import numpy as np
import pandas as pd

BASE = os.environ.get("PROCESSING_BASE", "/opt/ml/processing")
MERCHANTS = ["electronics", "fuel", "grocery", "online", "travel"]
FEATURES = ["log_amount", "is_night", "distance_km", "far_from_home", "txn_count_24h"] + ["merchant_" + m for m in MERCHANTS]


def features(df):
    f = pd.DataFrame(index=df.index)
    f["log_amount"] = np.log1p(df["amount"]).round(5)
    f["is_night"] = df["hour"].isin([0, 1, 2, 3, 4]).astype(int)
    f["distance_km"] = df["distance_from_home_km"].clip(upper=500)
    f["far_from_home"] = (df["distance_from_home_km"] > 50).astype(int)
    f["txn_count_24h"] = df["txn_count_24h"]
    for m in MERCHANTS:
        f["merchant_" + m] = (df["merchant_category"] == m).astype(int)
    return f[FEATURES]


def main():
    files = sorted(glob.glob(os.path.join(BASE, "input", "*.csv")))
    if not files:
        raise SystemExit("no input CSV in " + os.path.join(BASE, "input"))
    raw = pd.concat([pd.read_csv(f, parse_dates=["event_time"]) for f in files], ignore_index=True).sort_values("event_time")
    data = pd.concat([raw["is_fraud"].reset_index(drop=True), features(raw).reset_index(drop=True)], axis=1)
    n = len(data)
    a, b = int(n * 0.70), int(n * 0.85)
    for name, part in (("train", data.iloc[:a]), ("validation", data.iloc[a:b]), ("test", data.iloc[b:])):
        os.makedirs(os.path.join(BASE, name), exist_ok=True)
        part.to_csv(os.path.join(BASE, name, name + ".csv"), header=False, index=False)
        print("{}: {} rows, fraud rate {:.4f}".format(name, len(part), part["is_fraud"].mean()))


if __name__ == "__main__":
    main()
