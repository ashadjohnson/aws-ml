"""Shared paths and helpers for the Lesson 1 lab. REPO_ROOT is the tutoring/ folder."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:  # lets the lab import common/ without installing a package
    sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "data" / "lesson01"
CSV_PATH = DATA_DIR / "raw" / "events.csv"
JSON_PATH = DATA_DIR / "raw" / "events.jsonl"
CSV_GZ_PATH = DATA_DIR / "compressed" / "events.csv.gz"
PARQUET_DIR = DATA_DIR / "parquet"
S3_PREFIX = "lesson01"


def dir_size(path: Path) -> int:
    """Total bytes of a file or of every file under a directory."""
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n:,.1f} TB"
