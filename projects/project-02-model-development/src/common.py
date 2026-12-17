"""Shared helpers for capstone P2: data loading, metrics and the experiment log."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

DATA = Path("output/data")
FEATURES = ["log_amount", "is_night", "distance_km", "far_from_home", "txn_count_24h", "merchant_electronics",
            "merchant_fuel", "merchant_grocery", "merchant_online", "merchant_travel"]
COST_FN, COST_FP = 100.0, 5.0          # a missed fraud costs ~$100, a review costs ~$5


def load(split: str) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(DATA / f"{split}.csv", header=None, names=["is_fraud", *FEATURES])
    return df[FEATURES], df["is_fraud"].to_numpy()


def data_hash() -> str:
    h = hashlib.sha256()
    for split in ("train", "validation", "test"):
        h.update((DATA / f"{split}.csv").read_bytes())
    return h.hexdigest()[:16]


def scores(y, p) -> dict:
    return {"pr_auc": round(float(average_precision_score(y, p)), 4), "roc_auc": round(float(roc_auc_score(y, p)), 4)}


def log_run(name: str, params: dict, metrics: dict, stage: str) -> dict:
    """Append one run to output/experiments.jsonl (what MLflow / SageMaker Experiments would record)."""
    run = {"run_id": hashlib.sha1(f"{name}{params}{time.time()}".encode()).hexdigest()[:10], "name": name,
           "stage": stage, "params": params, "metrics": metrics, "data_hash": data_hash(), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open("output/experiments.jsonl", "a") as fh:
        fh.write(json.dumps(run) + "\n")
    return run


def runs() -> list[dict]:
    path = Path("output/experiments.jsonl")
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
