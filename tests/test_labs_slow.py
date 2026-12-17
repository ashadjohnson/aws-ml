"""Run every lab and capstone end to end (local steps only), then its validator.

Slow: deselected by `pytest -m "not slow"`. Run one with `pytest -m slow -k D3-L01`.
These never call AWS: steps marked `aws: true` are skipped and MLA_AWS_CONFIRMED is unset.
"""
import pytest

from aws_ml_course.configuration import load_settings
from aws_ml_course.labs import discover_labs, discover_projects, run_command

EXERCISES = discover_labs() + discover_projects()


@pytest.mark.slow
@pytest.mark.parametrize("ex", EXERCISES, ids=lambda e: e.id)
def test_exercise_runs_and_validates(ex):
    settings = load_settings()
    if ex.cleanup_local:
        run_command(ex.cleanup_local, ex.directory, settings)
    for step in ex.local_steps:
        result = run_command(step.run, ex.directory, settings, timeout=900)
        assert result.ok, f"step {step.name!r} failed:\n{result.output[-3000:]}"
    result = run_command(ex.validate, ex.directory, settings, timeout=600)
    assert result.ok, f"validation failed:\n{result.output[-3000:]}"
