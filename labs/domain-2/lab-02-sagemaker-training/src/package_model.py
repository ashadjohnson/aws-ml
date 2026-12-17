"""Step 3 - package output/model/ the way SageMaker does after a training job: model.tar.gz with files at the root."""
import tarfile
from pathlib import Path

from aws_ml_course.labkit import heading

model_dir = Path("output/model")
archive = Path("output/model.tar.gz")
with tarfile.open(archive, "w:gz") as tar:
    for f in sorted(model_dir.iterdir()):
        tar.add(f, arcname=f.name)
heading("model.tar.gz")
with tarfile.open(archive) as tar:
    for m in tar.getmembers():
        print(f"  {m.size:>9} bytes  {m.name}")
print(f"archive size {archive.stat().st_size} bytes. Endpoints extract it to /opt/ml/model.")
