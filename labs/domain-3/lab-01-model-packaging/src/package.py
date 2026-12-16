"""Step 2 - model.tar.gz layout for the SageMaker framework containers."""
import tarfile
from pathlib import Path

from aws_ml_course.labkit import heading

archive = Path("output/model.tar.gz")
with tarfile.open(archive, "w:gz") as tar:
    tar.add("output/model/model.joblib", arcname="model.joblib")
    tar.add("output/model/metadata.json", arcname="metadata.json")
    tar.add("src/inference.py", arcname="code/inference.py")
    tar.add("src/requirements.txt", arcname="code/requirements.txt")
heading("model.tar.gz")
for m in tarfile.open(archive).getmembers():
    print(f"  {m.size:>8}  {m.name}")
print("At startup the container extracts this to /opt/ml/model, installs code/requirements.txt and imports code/inference.py")
