"""A local model registry with SageMaker Model Registry semantics: a model package group, numbered versions,
approval status (PendingManualApproval -> Approved / Rejected) and an event on every status change.

The event has the shape of the EventBridge "SageMaker Model Package State Change" event, so the same rule
pattern that triggers CI/CD in AWS (events/model-approved.json) is tested locally by orchestration.py.

  python src/registry.py list
  python src/registry.py approve 1 --reviewer risk-team
  python src/registry.py reject 2 --reviewer risk-team --reason "recall dropped on online merchants"
"""
import argparse
import json
import time
from pathlib import Path

REGISTRY = Path("output/registry.json")
EVENTS = Path("output/events.jsonl")
GROUP = "mla-fraud-detector"


def load() -> dict:
    return json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {"group": GROUP, "versions": []}


def save(reg: dict) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(reg, indent=2))


def emit(version: dict) -> dict:
    event = {"version": "0", "source": "aws.sagemaker", "detail-type": "SageMaker Model Package State Change",
             "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "region": "us-east-1",
             "detail": {"ModelPackageGroupName": GROUP, "ModelPackageVersion": version["version"],
                        "ModelApprovalStatus": version["status"],
                        "ModelPackageArn": f"arn:aws:sagemaker:us-east-1:111122223333:model-package/{GROUP}/{version['version']}"}}
    with EVENTS.open("a") as fh:
        fh.write(json.dumps(event) + "\n")
    return event


def register(entry: dict) -> dict:
    reg = load()
    version = {"version": len(reg["versions"]) + 1, "status": "PendingManualApproval", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
               **entry, "history": []}
    reg["versions"].append(version)
    save(reg)
    emit(version)
    return version


def set_status(number: int, status: str, reviewer: str, reason: str = "") -> dict:
    reg = load()
    version = next((v for v in reg["versions"] if v["version"] == number), None)
    if version is None:
        raise SystemExit(f"no version {number} in {GROUP}")
    if version["status"] != "PendingManualApproval":
        raise SystemExit(f"version {number} is already {version['status']}")
    version["history"].append({"from": version["status"], "to": status, "by": reviewer, "reason": reason,
                               "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    version["status"] = status
    save(reg)
    emit(version)
    return version


def latest_approved() -> dict | None:
    approved = [v for v in load()["versions"] if v["status"] == "Approved"]
    return approved[-1] if approved else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["list", "approve", "reject"])
    ap.add_argument("version", type=int, nargs="?")
    ap.add_argument("--reviewer", default="")
    ap.add_argument("--reason", default="")
    a = ap.parse_args()
    if a.action == "list":
        for v in load()["versions"]:
            print(f"v{v['version']}  {v['status']:<22} month {v['month']}  PR-AUC {v['metrics']['pr_auc']}  data {v['data_hash']}  "
                  f"code {v['code_hash']}  execution {v['execution_id']}")
        return
    if a.version is None or not a.reviewer:
        raise SystemExit("approve/reject need a version number and --reviewer (an approval is a named person's decision)")
    v = set_status(a.version, "Approved" if a.action == "approve" else "Rejected", a.reviewer, a.reason)
    print(f"{GROUP} v{v['version']} -> {v['status']} by {a.reviewer}; event written to {EVENTS}")


if __name__ == "__main__":
    main()
