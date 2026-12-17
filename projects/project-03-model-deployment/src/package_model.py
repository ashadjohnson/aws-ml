"""Package Capstone 2's model the way SageMaker expects: model.tar.gz with the artifact at the root and the
handlers in code/. Rebuilds P2 if its model is missing."""
import json
import shutil
import subprocess
import sys
import tarfile

from common import MODEL_DIR, P2

from aws_ml_course.labkit import out, write_json


def ensure_p2():
    if (P2 / "output/model/model.joblib").exists():
        print("using Capstone 2's model (../project-02-model-development/output/model)")
        return
    print("Capstone 2 model not found: running P2's local steps (about a minute)")
    for script in ("prepare_data.py", "baselines.py", "tune.py", "evaluate.py", "model_card.py"):
        subprocess.run([sys.executable, f"src/{script}"], cwd=P2, check=True, stdout=subprocess.DEVNULL)


def main():
    ensure_p2()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("model.joblib", "inference_config.json"):
        shutil.copy(P2 / "output/model" / name, MODEL_DIR / name)
    registry = json.loads((P2 / "output/registry.json").read_text())["versions"][-1]
    tar = out("model.tar.gz")
    with tarfile.open(tar, "w:gz") as tf:
        tf.add(MODEL_DIR / "model.joblib", arcname="model.joblib")
        tf.add(MODEL_DIR / "inference_config.json", arcname="inference_config.json")
        tf.add("src/inference.py", arcname="code/inference.py")
    with tarfile.open(tar) as tf:
        names = tf.getnames()
    cfg = json.loads((MODEL_DIR / "inference_config.json").read_text())
    write_json(out("package.json"), {"artifact": str(tar), "contents": names, "bytes": tar.stat().st_size,
                                     "threshold": cfg["threshold"], "registry_version": registry["version"],
                                     "registry_status": registry["status"], "data_hash": registry["data_hash"]})
    print(f"{tar}  {tar.stat().st_size / 1024:.0f} KB")
    for n in names:
        print(f"  {n}")
    print(f"threshold {cfg['threshold']} | registry version {registry['version']} ({registry['status']})")
    if registry["status"] != "Approved":
        print("Note: in a real pipeline only an Approved package is deployed. Here we package the pending version for "
              "testing; deploy_aws.py refuses unless you pass --allow-pending.")


if __name__ == "__main__":
    main()
