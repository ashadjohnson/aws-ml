"""Use Capstone 1's model-ready splits if they exist; otherwise build the same splits here."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

from common import DATA, data_hash

P1 = Path("../project-01-data-engineering/output/processing")


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    if (P1 / "manifest.json").exists():
        for split in ("train", "validation", "test"):
            shutil.copy(P1 / split / f"{split}.csv", DATA / f"{split}.csv")
        shutil.copy(P1 / "manifest.json", DATA / "manifest.json")
        print("using Capstone 1 outputs (../project-01-data-engineering/output/processing)")
    else:
        print("Capstone 1 outputs not found: building the same dataset with P1's scripts")
        p1 = Path("../project-01-data-engineering")
        for script in ("generate_raw.py", "lambda_validate.py", "etl_job.py", "processing_features.py"):
            subprocess.run([sys.executable, f"src/{script}"], cwd=p1, check=True, stdout=subprocess.DEVNULL)
        return main()
    manifest = json.loads((DATA / "manifest.json").read_text())
    for split, info in manifest["splits"].items():
        print(f"  {split:<10} {info['rows']:>6} rows  fraud rate {info['fraud_rate']:.2%}  {info['from'][:10]} .. {info['to'][:10]}")
    print(f"data hash {data_hash()} (recorded with every experiment run)")


if __name__ == "__main__":
    main()
