"""SageMaker Processing script: curated Parquet -> model-ready train/validation/test CSVs.

Runs unchanged as a SageMaker Processing job (inputs under /opt/ml/processing/input, outputs under
/opt/ml/processing/output) or locally (falls back to the project's output/ folders).
- Features: log amount, night flag, merchant one-hot, distance bucket, velocity flag
- Time-based split (no shuffling): first 70 days train, next 10 validation, last 10 test
- XGBoost CSV convention: label first, no header; plus a manifest and data-quality report
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

IN = Path(os.environ.get("PROCESSING_INPUT", "/opt/ml/processing/input"))
OUT = Path(os.environ.get("PROCESSING_OUTPUT", "/opt/ml/processing/output"))
if not IN.exists():
    IN, OUT = Path("output/s3/local-bucket/curated/transactions"), Path("output/processing")
MERCHANTS = ["electronics", "fuel", "grocery", "online", "travel"]


def features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame({"is_fraud": df["is_fraud"].astype(int)})
    f["log_amount"] = np.log1p(df["amount"]).round(5)
    f["is_night"] = df["hour"].between(0, 4).astype(int)
    f["distance_km"] = df["distance_from_home_km"]
    f["far_from_home"] = (df["distance_from_home_km"] > 50).astype(int)
    f["txn_count_24h"] = df["txn_count_24h"]
    for m in MERCHANTS:
        f[f"merchant_{m}"] = (df["merchant_category"] == m).astype(int)
    return f


def main():
    import pyarrow.dataset as ds
    df = ds.dataset(str(IN), format="parquet", partitioning="hive").to_table().to_pandas().sort_values("event_time")
    day = (df["event_time"] - df["event_time"].min()).dt.days
    splits = {"train": df[day < 70], "validation": df[(day >= 70) & (day < 80)], "test": df[day >= 80]}
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"feature_columns": None, "splits": {}}
    quality = {"checks": []}
    for name, part in splits.items():
        f = features(part)
        manifest["feature_columns"] = list(f.columns[1:])
        path = OUT / name / f"{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        f.to_csv(path, header=False, index=False)
        manifest["splits"][name] = {"rows": len(f), "fraud_rate": round(float(f.is_fraud.mean()), 4),
                                    "from": str(part.event_time.min()), "to": str(part.event_time.max()),
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16]}
        quality["checks"].append({"split": name, "nulls": int(f.isna().sum().sum()),
                                  "label_values": sorted(f.is_fraud.unique().tolist())})
    tr, te = splits["train"], splits["test"]
    quality["time_ordered"] = bool(tr.event_time.max() < splits["validation"].event_time.min() <= te.event_time.min())
    quality["id_overlap_train_test"] = int(len(set(tr.transaction_id) & set(te.transaction_id)))
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (OUT / "data_quality.json").write_text(json.dumps(quality, indent=2))
    print(json.dumps(manifest["splits"], indent=2))
    print(f"features: {manifest['feature_columns']}")
    print(f"quality: time ordered={quality['time_ordered']}, train/test id overlap={quality['id_overlap_train_test']}, "
          f"nulls={sum(c['nulls'] for c in quality['checks'])}")
    return 0 if quality["time_ordered"] and quality["id_overlap_train_test"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
