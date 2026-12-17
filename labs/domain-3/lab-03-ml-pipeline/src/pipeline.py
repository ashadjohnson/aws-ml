"""A small local pipeline engine with the semantics of SageMaker Pipelines.

- Parameters are set per execution (--auc-threshold, --max-iter).
- Steps declare inputs; outputs of one step feed the next (data dependencies define the DAG order).
- Steps with caching enabled reuse earlier outputs when their code and inputs are unchanged.
- A ConditionStep reads evaluation.json (a PropertyFile) and routes to RegisterModel or a FailStep.
- Every execution is appended to an experiment log (output/experiments.jsonl).
"""
import argparse
import hashlib
import inspect
import json
import shutil
import sys
import time
import uuid
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).parent))
import evaluate  # noqa: E402
import preprocess  # noqa: E402
import registry  # noqa: E402

CACHE = Path("output/cache")


def cached_step(name, fn, inputs: dict, enable_cache=True):
    key = hashlib.sha256((inspect.getsource(fn) + json.dumps(inputs, sort_keys=True)).encode()).hexdigest()[:16]
    target = CACHE / f"{name}-{key}"
    meta = target / "_outputs.json"
    if enable_cache and meta.exists():
        print(f"  {name}: cache hit ({target.name}) - reusing outputs")
        return json.loads(meta.read_text()), True
    shutil.rmtree(target, ignore_errors=True)
    t0 = time.perf_counter()
    outputs = fn(output_dir=target, **inputs)
    meta.write_text(json.dumps(outputs))
    print(f"  {name}: executed in {time.perf_counter() - t0:.2f}s")
    return outputs, False


def train(train_csv: str, validation_csv: str, max_iter: int, learning_rate: float, output_dir: Path) -> dict:
    tr = pd.read_csv(train_csv)
    model = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=learning_rate, random_state=0)
    model.fit(tr.drop(columns="churned"), tr.churned)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.joblib")
    return {"model": str(output_dir / "model.joblib")}


def process_step(output_dir: Path, seed: int) -> dict:
    return preprocess.run(output_dir, seed)


def evaluate_step(output_dir: Path, model: str, test_csv: str) -> dict:
    return evaluate.run(model, test_csv, output_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--auc-threshold", type=float, default=0.60)      # ParameterFloat("AucThreshold")
    ap.add_argument("--max-iter", type=int, default=100)              # ParameterInteger("MaxIter")
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--expect-fail", action="store_true", help="exit 0 if the FailStep is reached (lab step 4)")
    a = ap.parse_args()
    execution = f"exec-{uuid.uuid4().hex[:8]}"
    print(f"Pipeline churn-training, execution {execution}, parameters {vars(a)}")
    steps = {}
    proc, steps["Process"] = cached_step("Process", process_step, {"seed": 3})
    model, steps["Train"] = cached_step("Train", train, {"train_csv": proc["train"], "validation_csv": proc["validation"],
                                                          "max_iter": a.max_iter, "learning_rate": a.learning_rate})
    ev, steps["Evaluate"] = cached_step("Evaluate", evaluate_step, {"model": model["model"], "test_csv": proc["test"]},
                                        enable_cache=False)
    auc = json.loads(Path(ev["evaluation"]).read_text())["metrics"]["auc"]["value"]     # JsonGet(PropertyFile, "metrics.auc.value")
    passed = auc >= a.auc_threshold
    print(f"  CheckAUC: auc={auc} >= {a.auc_threshold}? {passed}")
    record = {"execution": execution, "parameters": vars(a), "auc": auc, "cache_hits": [k for k, v in steps.items() if v],
              "status": "Succeeded" if passed else "Failed", "time": time.time()}
    if passed:
        version = registry.register(model["model"], {"auc": auc}, {"max_iter": a.max_iter, "learning_rate": a.learning_rate},
                                    {"train_data": proc["train"], "test_data": proc["test"], "execution": execution})
        record["registered_version"] = version
        print(f"  RegisterModel: churn-model version {version} (PendingManualApproval)")
    else:
        record["failure_reason"] = "BelowThreshold: AUC below threshold"
        print("  FailStep BelowThreshold: AUC below threshold - nothing registered")
    with Path("output/experiments.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    sys.exit(0 if passed or a.expect_fail else 1)


if __name__ == "__main__":
    main()
