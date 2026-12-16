"""Step 2 - emulate the training container's environment and run train.py twice."""
import os
import re
import subprocess
import sys
from pathlib import Path

from aws_ml_course.labkit import heading, write_json

METRIC_DEFINITIONS = [{"Name": "validation:auc", "Regex": r"validation:auc=([0-9.]+)"},
                      {"Name": "train:auc", "Regex": r"train:auc=([0-9.]+)"}]
env = dict(os.environ, SM_MODEL_DIR="output/model", SM_CHANNEL_TRAIN="output/data/train",
           SM_CHANNEL_VALIDATION="output/data/validation", SM_OUTPUT_DIR="output",
           SM_HPS='{"learning-rate": 0.05, "max-iter": 300}')
Path("output/failure").unlink(missing_ok=True)

heading("Run 1: python train.py --learning-rate 0.05 --max-iter 300")
ok = subprocess.run([sys.executable, "src/train.py", "--learning-rate", "0.05", "--max-iter", "300"],
                    env=env, capture_output=True, text=True)
print(ok.stdout)
metrics = {d["Name"]: float(m.group(1)) for d in METRIC_DEFINITIONS
           for m in [re.search(d["Regex"], ok.stdout)] if m}
print("metrics parsed with MetricDefinitions regexes:", metrics)

heading("Run 2: python train.py --learning-rate -1  (expected to fail)")
bad = subprocess.run([sys.executable, "src/train.py", "--learning-rate", "-1"], env=env, capture_output=True, text=True)
print(f"exit code {bad.returncode}; output/failure says: {Path('output/failure').read_text()}")
write_json("output/local_runs.json", {"good_exit": ok.returncode, "metrics": metrics, "bad_exit": bad.returncode,
                                      "failure_reason": Path("output/failure").read_text()})
sys.exit(0 if ok.returncode == 0 and bad.returncode != 0 else 1)
