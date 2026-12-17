"""A local model registry with SageMaker Model Registry semantics (group -> versions -> approval status)."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PATH = Path("output/registry.json")
STATUSES = {"PendingManualApproval", "Approved", "Rejected"}


def _load() -> dict:
    return json.loads(PATH.read_text()) if PATH.exists() else {"ModelPackageGroupName": "churn-model", "versions": []}


def _save(reg: dict) -> None:
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(reg, indent=2))


def register(model_data: str, metrics: dict, params: dict, lineage: dict, status: str = "PendingManualApproval") -> int:
    reg = _load()
    version = len(reg["versions"]) + 1
    reg["versions"].append({"ModelPackageVersion": version, "ModelApprovalStatus": status, "ModelData": model_data,
                            "Metrics": metrics, "HyperParameters": params, "Lineage": lineage,
                            "CreationTime": datetime.now(timezone.utc).isoformat()})
    _save(reg)
    return version


def set_status(version: int, status: str, description: str = "") -> None:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    reg = _load()
    v = next(x for x in reg["versions"] if x["ModelPackageVersion"] == version)
    v["ModelApprovalStatus"], v["ApprovalDescription"] = status, description
    _save(reg)
    print(f"version {version} -> {status}   (in SageMaker this emits an EventBridge "
          "'SageMaker Model Package State Change' event that can start deployment)")


def latest_approved() -> dict | None:
    approved = [v for v in _load()["versions"] if v["ModelApprovalStatus"] == "Approved"]
    return max(approved, key=lambda v: v["ModelPackageVersion"]) if approved else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("approve"); a.add_argument("--version", type=int); a.add_argument("--best", action="store_true")
    r = sub.add_parser("reject"); r.add_argument("--version", type=int, required=True)
    sub.add_parser("list"); sub.add_parser("latest-approved")
    args = ap.parse_args()
    if args.cmd == "approve":
        versions = _load()["versions"]
        if not versions:
            sys.exit("registry is empty - run the pipeline first")
        v = max(versions, key=lambda x: x["Metrics"]["auc"]) if args.best else next(
            x for x in versions if x["ModelPackageVersion"] == args.version)
        set_status(v["ModelPackageVersion"], "Approved", f"AUC {v['Metrics']['auc']} on held-out test set")
    elif args.cmd == "reject":
        set_status(args.version, "Rejected")
    elif args.cmd == "list":
        for v in _load()["versions"]:
            print(f"  v{v['ModelPackageVersion']}  {v['ModelApprovalStatus']:<22} auc={v['Metrics']['auc']}  "
                  f"params={v['HyperParameters']}")
    else:
        v = latest_approved()
        print("latest approved:", f"v{v['ModelPackageVersion']} {v['ModelData']}" if v else "none")
