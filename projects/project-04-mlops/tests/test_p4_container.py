"""Run the AWS pipeline's container scripts locally, chained the way the SageMaker Pipeline chains them:
preprocess.py -> sklearn_train.py (the course's generic trainer) -> model.tar.gz -> evaluate.py."""
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from features import FEATURES, features, make_month  # noqa: E402

from aws_ml_course.container_scripts import DIRECTORY  # noqa: E402


def run(script, env):
    subprocess.run([sys.executable, str(script)], check=True, env=os.environ | env, capture_output=True, text=True)


def test_container_chain(tmp_path):
    base = tmp_path / "processing"
    (base / "input").mkdir(parents=True)
    raw = pd.concat([make_month(1), make_month(2)])
    raw.to_csv(base / "input" / "month.csv", index=False)
    run(HERE / "src/container/preprocess.py", {"PROCESSING_BASE": str(base)})

    # the container's features equal src/features.py's features (no training/serving skew)
    train = pd.read_csv(base / "train/train.csv", header=None, names=["is_fraud", *FEATURES])
    expected = features(raw.sort_values("event_time")).reset_index(drop=True).iloc[: len(train)]
    pd.testing.assert_frame_equal(train[FEATURES], expected, check_dtype=False)

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    subprocess.run([sys.executable, str(DIRECTORY / "sklearn_train.py"), "--target", "0", "--numeric", ",".join(FEATURES),
                    "--model", "hgb", "--params", json.dumps({"max_iter": 50, "class_weight": "balanced"})],
                   check=True, capture_output=True, env=os.environ | {"SM_CHANNEL_TRAIN": str(base / "train"), "SM_MODEL_DIR": str(model_dir)})
    (base / "model").mkdir()
    with tarfile.open(base / "model" / "model.tar.gz", "w:gz") as tf:
        tf.add(model_dir / "model.joblib", arcname="model.joblib")
    run(HERE / "src/container/evaluate.py", {"PROCESSING_BASE": str(base)})
    report = json.loads((base / "evaluation" / "evaluation.json").read_text())
    assert report["metrics"]["pr_auc"]["value"] > 0.15
