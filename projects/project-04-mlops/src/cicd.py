"""The release pipeline (CodePipeline-shaped), triggered by registry approval events:

  Source (approved model package) -> Build (ci_checks) -> DeployStaging -> SmokeTest -> ManualApproval -> DeployProd

Only "Approved" events start a release - the same filter as events/rule-model-approved.json. Each environment keeps
the previous version so a rollback is a pointer change. Production needs a second, explicit approval
(--approve-prod NAME); without it the release stops at ManualApproval and can be resumed later.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).parent))
import ci_checks  # noqa: E402
import orchestration  # noqa: E402
import registry  # noqa: E402
from features import features, make_month  # noqa: E402

STATE = Path("output/cicd_state.json")
ENVS = Path("output/environments")
RULE = "events/rule-model-approved.json"


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"processed_events": 0, "waiting": None}


def deploy(env: str, version: dict) -> dict:
    target = ENVS / env
    current = json.loads((target / "manifest.json").read_text()) if (target / "manifest.json").exists() else None
    if current and current["version"] != version["version"]:
        shutil.rmtree(target / "previous", ignore_errors=True)
        (target / "previous").mkdir(parents=True)
        for f in ("model.joblib", "manifest.json"):
            shutil.copy(target / f, target / "previous" / f)
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(version["artifact"], target / "model.joblib")
    manifest = {"version": version["version"], "threshold": version["metrics"]["threshold"], "data_hash": version["data_hash"],
                "code_hash": version["code_hash"], "deployed": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "previous_version": (current.get("previous_version") if current["version"] == version["version"] else current["version"])
                if current else None}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def smoke_test(env: str, version: dict) -> tuple[bool, str]:
    model = joblib.load(ENVS / env / "model.joblib")
    raw = make_month(version["month"]).sort_values("event_time").tail(1500)
    X, y = features(raw), raw["is_fraud"].to_numpy()
    lat = []
    for i in range(50):
        t0 = time.perf_counter()
        model.predict_proba(X.iloc[[i]])
        lat.append((time.perf_counter() - t0) * 1000)
    p99 = float(np.percentile(lat, 99))
    pr_auc = float(average_precision_score(y, model.predict_proba(X)[:, 1]))
    expected = version["metrics"]["pr_auc"]
    ok = p99 < 50 and abs(pr_auc - expected) < 0.15
    return ok, f"single-row p99 {p99:.1f} ms (< 50), PR-AUC on recent data {pr_auc:.3f} (registered {expected})"


def release(version: dict, approver: str | None, log: list) -> str:
    def stage(name, ok, detail):
        log.append({"version": version["version"], "stage": name, "ok": ok, "detail": detail, "at": time.strftime("%H:%M:%S")})
        print(f"  {name:<15} {'OK' if ok else 'FAILED':<7} {detail}")
        return ok

    print(f"release of {registry.GROUP} v{version['version']}")
    stage("Source", True, f"model package v{version['version']} (Approved by {version['history'][-1]['by']}), data {version['data_hash']}")
    results = ci_checks.run()
    failed = [r["check"] for r in results if not r["ok"]]
    if not stage("Build", not failed, f"{len(results) - len(failed)}/{len(results)} CI checks passed" + (f"; failed: {failed}" if failed else "")):
        return "failed"
    m = deploy("staging", version)
    stage("DeployStaging", True, f"staging now v{m['version']} (previous {m['previous_version']})")
    ok, detail = smoke_test("staging", version)
    if not stage("SmokeTest", ok, detail):
        return "failed"
    if not approver:
        stage("ManualApproval", False, "waiting: rerun with --approve-prod <name> to promote to production")
        return "waiting"
    stage("ManualApproval", True, f"approved for production by {approver}")
    m = deploy("prod", version)
    stage("DeployProd", True, f"production now v{m['version']} " + (f"(v{m['previous_version']} kept for rollback)" if m["previous_version"]
                                                                       else "(first production deployment)"))
    return "released"


def rollback(env: str) -> None:
    target = ENVS / env
    if not (target / "previous" / "manifest.json").exists():
        raise SystemExit(f"{env} has no previous version to roll back to")
    for f in ("model.joblib", "manifest.json"):
        shutil.copy(target / "previous" / f, target / f)
    print(f"{env} rolled back to v{json.loads((target / 'manifest.json').read_text())['version']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--approve-prod", metavar="NAME", help="the person approving the production deployment")
    ap.add_argument("--rollback", choices=["staging", "prod"])
    a = ap.parse_args()
    if a.rollback:
        return rollback(a.rollback)
    state, log = load_state(), []
    pattern = orchestration.load_template(RULE, {"model_package_group": registry.GROUP})
    events = [json.loads(line) for line in Path(registry.EVENTS).read_text().splitlines()] if Path(registry.EVENTS).exists() else []
    queue = []
    if state["waiting"]:
        queue.append(state["waiting"])
    for e in events[state["processed_events"]:]:
        v = e["detail"]["ModelPackageVersion"]
        if orchestration.matches(pattern, e):
            queue.append(v)
        else:
            print(f"ignored event: v{v} {e['detail']['ModelApprovalStatus']} (only Approved starts a release)")
    state["processed_events"], state["waiting"] = len(events), None
    if not queue:
        print("no approved versions waiting for release")
    versions = {v["version"]: v for v in registry.load()["versions"]}
    outcomes = {}
    for number in dict.fromkeys(queue):
        outcome = release(versions[number], a.approve_prod, log)
        outcomes[number] = outcome
        if outcome == "waiting":
            state["waiting"] = number
    STATE.write_text(json.dumps(state, indent=2))
    with open("output/deployments.jsonl", "a") as fh:
        for entry in log:
            fh.write(json.dumps(entry) + "\n")
    for env in ("staging", "prod"):
        mf = ENVS / env / "manifest.json"
        print(f"{env}: " + (f"v{json.loads(mf.read_text())['version']}" if mf.exists() else "nothing deployed"))
    sys.exit(1 if "failed" in outcomes.values() else 0)


if __name__ == "__main__":
    main()
