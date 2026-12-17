"""Local retraining pipeline with the shape of the SageMaker Pipeline in sagemaker_pipeline_aws.py.

  DataQuality -> Preprocess -> Train -> Evaluate -> Condition -> Register (PendingManualApproval) | Fail

The Condition step implements champion/challenger: the challenger must clear an absolute floor AND must not be
worse than the current Approved model (the champion) re-scored on the SAME new holdout. Comparing against the
champion's old metrics would compare two different test sets.

  python src/pipeline.py --month 2
  python src/pipeline.py --month 4 --inject label_bug --expect-fail
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).parent))
import registry  # noqa: E402
from features import FEATURES, check_schema, features, frame_hash, make_month, psi  # noqa: E402

MIN_PR_AUC = 0.15           # absolute floor (the fraud rate is ~2%, so a random model scores ~0.02)
TOLERANCE = 0.02            # challenger may be this much below the champion (noise) and still be registered
PSI_ALERT = 0.25
WINDOW_MONTHS = 2           # retrain on a rolling window: the previous month plus the new one
PARAMS = {"learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 40, "max_iter": 200,
          "class_weight": "balanced", "random_state": 0}
COST_FN, COST_FP = 100.0, 5.0
RUNS = Path("output/executions")


class StepFailed(Exception):
    pass


def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(Path("src").glob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def best_threshold(y, p) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    costs = [COST_FN * ((p < t) & (y == 1)).sum() + COST_FP * ((p >= t)).sum() for t in grid]
    return round(float(grid[int(np.argmin(costs))]), 3)


def run(month: int, inject: str) -> dict:
    execution_id = uuid.uuid4().hex[:8]
    workdir = RUNS / execution_id
    workdir.mkdir(parents=True, exist_ok=True)
    steps, ctx = [], {"month": month, "inject": inject}

    def step(name, fn):
        t0 = time.perf_counter()
        try:
            detail = fn()
            steps.append({"name": name, "status": "Succeeded", "seconds": round(time.perf_counter() - t0, 2), "detail": detail})
            print(f"  {name:<12} Succeeded  {detail}")
        except StepFailed as exc:
            steps.append({"name": name, "status": "Failed", "seconds": round(time.perf_counter() - t0, 2), "detail": str(exc)})
            print(f"  {name:<12} FAILED     {exc}")
            raise

    def data_quality():
        new = make_month(month, inject)
        problems = check_schema(new)
        if problems:
            raise StepFailed("new month: " + "; ".join(problems))
        older = [make_month(m) for m in range(max(1, month - WINDOW_MONTHS + 1), month)]
        raw = pd.concat([*older, new], ignore_index=True)
        if len(raw) < 1000 or raw["is_fraud"].sum() < 30:
            raise StepFailed(f"too little data: {len(raw)} rows, {raw['is_fraud'].sum()} frauds")
        ctx["raw"] = raw
        champion = registry.latest_approved()
        drift = {}
        if champion:
            ref = pd.read_csv(RUNS / champion["execution_id"] / "train_features.csv")
            cur = features(new)
            drift = {f: round(psi(ref[f].to_numpy(), cur[f].to_numpy()), 3) for f in FEATURES}
        ctx["drift"] = drift
        alerts = {f: v for f, v in drift.items() if v > PSI_ALERT}
        ctx["drift_alerts"] = alerts
        msg = f"window of {len(older) + 1} month(s): {len(raw)} rows, fraud rate {raw['is_fraud'].mean():.2%}"
        if alerts:
            msg += f"; DRIFT vs champion's training data: {alerts} (retraining is the response, continuing)"
        return msg

    def preprocess():
        raw = ctx["raw"].sort_values("event_time")
        X, y = features(raw), raw["is_fraud"].to_numpy()
        n = len(raw)
        a, b = int(n * 0.70), int(n * 0.85)                 # time-ordered split: no future rows in training
        ctx["splits"] = {"train": (X.iloc[:a], y[:a]), "validation": (X.iloc[a:b], y[a:b]), "test": (X.iloc[b:], y[b:])}
        X.iloc[:a].to_csv(workdir / "train_features.csv", index=False)
        ctx["data_hash"] = frame_hash(raw)
        return f"train {a} / validation {b - a} / test {n - b} rows (time-ordered), data hash {ctx['data_hash']}"

    def train():
        Xtr, ytr = ctx["splits"]["train"]
        model = HistGradientBoostingClassifier(**PARAMS).fit(Xtr, ytr)
        joblib.dump(model, workdir / "model.joblib")
        ctx["model"] = model
        return f"HistGradientBoosting {PARAMS['max_iter']} iterations on {len(ytr)} rows"

    def evaluate():
        Xv, yv = ctx["splits"]["validation"]
        Xt, yt = ctx["splits"]["test"]
        t = best_threshold(yv, ctx["model"].predict_proba(Xv)[:, 1])
        pt = ctx["model"].predict_proba(Xt)[:, 1]
        ctx["metrics"] = {"pr_auc": round(float(average_precision_score(yt, pt)), 4), "threshold": t,
                          "test_frauds": int(yt.sum())}
        champion = registry.latest_approved()
        if champion:
            champ_model = joblib.load(RUNS / champion["execution_id"] / "model.joblib")
            ctx["champion"] = {"version": champion["version"],
                               "pr_auc_on_new_holdout": round(float(average_precision_score(yt, champ_model.predict_proba(Xt)[:, 1])), 4),
                               "pr_auc_when_registered": champion["metrics"]["pr_auc"]}
        (workdir / "evaluation.json").write_text(json.dumps({"metrics": ctx["metrics"], "champion": ctx.get("champion")}, indent=2))
        msg = f"challenger PR-AUC {ctx['metrics']['pr_auc']} on {int(yt.sum())} test frauds, threshold {t}"
        if ctx.get("champion"):
            msg += f"; champion v{champion['version']} on the same holdout {ctx['champion']['pr_auc_on_new_holdout']}"
        return msg

    def condition():
        m = ctx["metrics"]["pr_auc"]
        if m < MIN_PR_AUC:
            raise StepFailed(f"PR-AUC {m} below the floor {MIN_PR_AUC} - not registered")
        champ = ctx.get("champion")
        if champ and m < champ["pr_auc_on_new_holdout"] - TOLERANCE:
            raise StepFailed(f"challenger {m} worse than champion v{champ['version']} ({champ['pr_auc_on_new_holdout']}) - not registered")
        return "passed: " + (f"challenger {m} vs champion {champ['pr_auc_on_new_holdout']} (tolerance {TOLERANCE})" if champ
                             else f"{m} >= floor {MIN_PR_AUC} (no champion yet)")

    def register():
        v = registry.register({"month": month, "execution_id": execution_id, "metrics": ctx["metrics"], "params": PARAMS,
                               "data_hash": ctx["data_hash"], "code_hash": code_hash(), "git_commit": git_commit(),
                               "drift_alerts": ctx["drift_alerts"], "champion_at_registration": ctx.get("champion"),
                               "artifact": str(workdir / "model.joblib")})
        return f"{registry.GROUP} v{v['version']} PendingManualApproval (approve with: python src/registry.py approve {v['version']} --reviewer <name>)"

    print(f"execution {execution_id}  month {month}  inject={inject}")
    status = "Succeeded"
    try:
        for name, fn in [("DataQuality", data_quality), ("Preprocess", preprocess), ("Train", train), ("Evaluate", evaluate),
                         ("Condition", condition), ("Register", register)]:
            step(name, fn)
    except StepFailed:
        status = "Failed"
        steps.append({"name": "Fail", "status": "Executed", "seconds": 0, "detail": steps[-1]["detail"]})
    record = {"execution_id": execution_id, "month": month, "inject": inject, "status": status, "steps": steps,
              "drift": ctx.get("drift", {}), "metrics": ctx.get("metrics"), "champion": ctx.get("champion"),
              "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open("output/executions.jsonl", "a") as fh:
        fh.write(json.dumps(record) + "\n")
    print(f"execution {execution_id}: {status}")
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", type=int, required=True)
    ap.add_argument("--inject", choices=["none", "drift", "label_bug", "schema"], default="none")
    ap.add_argument("--expect-fail", action="store_true", help="exit 0 only if the execution fails (failure drills)")
    a = ap.parse_args()
    Path("output").mkdir(exist_ok=True)
    rec = run(a.month, a.inject)
    failed = rec["status"] == "Failed"
    sys.exit(0 if failed == a.expect_fail else 1)


if __name__ == "__main__":
    main()
