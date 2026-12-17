"""Shared fixtures. Every test gets its own data directory, so the learner's real progress is never touched."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("COLUMNS", "160")          # stable Rich wrapping in CLI output


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_ML_COURSE_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("MLA_AWS_CONFIRMED", raising=False)
    from aws_ml_course import cli

    if cli._ctx is not None:
        cli._ctx.db.close()
    cli._ctx = None
    yield tmp_path / "data"
    if cli._ctx is not None:
        cli._ctx.db.close()
    cli._ctx = None


@pytest.fixture(scope="session")
def course():
    from aws_ml_course.curriculum import load_course

    return load_course()


@pytest.fixture(scope="session")
def bank():
    from aws_ml_course.assessments import load_bank

    return load_bank(include_generated=False)


@pytest.fixture
def db(isolated_data):
    from aws_ml_course.database import Database

    database = Database(isolated_data / "test.sqlite3")
    yield database
    database.close()


sys.path.insert(0, str(ROOT / "scripts"))
