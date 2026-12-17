"""Static checks on every lab and project manifest: structure, safety and syntax."""
import py_compile
import re
from pathlib import Path

import pytest

from aws_ml_course.labs import discover_labs, discover_projects

LABS = discover_labs()
PROJECTS = discover_projects()
ALL = LABS + PROJECTS
# Code that runs *inside* AWS (Lambda handlers) is invoked by AWS, not by the learner.
RUNS_IN_AWS = {"lambda_validate.py"}


def test_counts():
    assert len(LABS) == 17
    assert [p.id for p in PROJECTS] == ["P1", "P2", "P3", "P4", "P5"]


def test_ids_unique():
    ids = [e.id for e in ALL]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("ex", ALL, ids=lambda e: e.id)
def test_manifest_complete(ex):
    assert ex.title and ex.domain and ex.objectives and ex.steps
    assert ex.readme.exists(), "README.md missing"
    assert (ex.directory / "validate.py").exists() and ex.validate
    assert ex.cleanup_local, "every exercise needs a local cleanup"
    assert ex.expected_output


@pytest.mark.parametrize("ex", ALL, ids=lambda e: e.id)
def test_aws_steps_are_opt_in_costed_and_cleaned_up(ex):
    for step in ex.steps:
        if step.billable:
            assert step.aws, f"{step.name}: billable steps must be aws: true (opt-in)"
            assert step.creates, f"{step.name}: billable steps must state what they create"
    if any(s.billable for s in ex.steps):
        assert ex.cleanup_aws, "exercises that create billable resources need cleanup.aws"
    if ex.aws_steps:
        assert ex.aws_permissions, "exercises with AWS steps must list IAM permissions"


@pytest.mark.parametrize("ex", ALL, ids=lambda e: e.id)
def test_local_steps_never_call_aws(ex):
    for step in ex.local_steps:
        assert "--aws" not in step.run and "--create" not in step.run and "--delete" not in step.run, step.name


@pytest.mark.parametrize("ex", ALL, ids=lambda e: e.id)
def test_python_compiles(ex, tmp_path):
    for path in ex.directory.rglob("*.py"):
        py_compile.compile(str(path), cfile=str(tmp_path / "x.pyc"), doraise=True)


@pytest.mark.parametrize("ex", ALL, ids=lambda e: e.id)
def test_aws_scripts_ask_before_touching_aws(ex):
    for path in (ex.directory / "src").rglob("*.py"):
        text = path.read_text()
        calls_aws = re.search(r"^\s*(import boto3|from sagemaker|import sagemaker)|boto3\.client", text, re.M)
        is_script = "__main__" in text  # helper modules are imported by a guarded script
        if path.name in RUNS_IN_AWS or not calls_aws or not is_script:
            continue
        assert re.search(r"require_aws_confirmation|aws_client|confirm_action", text), (
            f"{path.relative_to(ex.directory)} calls AWS without a confirmation guard"
        )


def test_readme_mentions_cleanup():
    for ex in ALL:
        assert "clean" in ex.readme.read_text().lower(), ex.id
