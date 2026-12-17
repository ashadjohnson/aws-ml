"""Hands-on lab and capstone project engine.

Each lab (``labs/domain-N/lab-XX-name/``) and project (``projects/project-XX-name/``)
is an independent directory described by a ``lab.yaml`` / ``project.yaml``
manifest. The manifest lists ordered steps; each step is a shell command run
from the lab directory. Steps flagged ``aws: true`` touch a real AWS account and
are skipped unless the learner passes ``--aws``. Steps flagged ``billable: true``
additionally require an explicit typed confirmation that lists the resources
they create. Nothing billable ever runs implicitly.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml

from .configuration import Settings, content_root


@dataclass(frozen=True)
class Step:
    name: str
    run: str
    aws: bool = False
    billable: bool = False
    creates: tuple[str, ...] = ()
    description: str = ""


@dataclass
class Exercise:
    id: str
    kind: str  # "lab" | "project"
    title: str
    directory: Path
    domain: str
    lesson: str | None
    estimated_minutes: int
    billable: bool
    objectives: list[str]
    prerequisites: list[str]
    packages: list[str]
    aws_permissions: list[str]
    steps: list[Step]
    validate: str | None
    cleanup_local: str | None
    cleanup_aws: str | None
    expected_output: str
    raw: dict = field(default_factory=dict)

    @property
    def readme(self) -> Path:
        return self.directory / "README.md"

    @property
    def local_steps(self) -> list[Step]:
        return [s for s in self.steps if not s.aws]

    @property
    def aws_steps(self) -> list[Step]:
        return [s for s in self.steps if s.aws]


def _load_manifest(path: Path, kind: str) -> Exercise:
    data = yaml.safe_load(path.read_text())
    steps = [
        Step(
            name=s["name"],
            run=s["run"],
            aws=bool(s.get("aws", False)),
            billable=bool(s.get("billable", False)),
            creates=tuple(s.get("creates", [])),
            description=s.get("description", ""),
        )
        for s in data.get("steps", [])
    ]
    cleanup = data.get("cleanup") or {}
    return Exercise(
        id=data["id"],
        kind=kind,
        title=data["title"],
        directory=path.parent,
        domain=data.get("domain", ""),
        lesson=data.get("lesson"),
        estimated_minutes=int(data.get("estimated_minutes", 45)),
        billable=bool(data.get("billable", False)) or any(s.billable for s in steps),
        objectives=list(data.get("objectives", [])),
        prerequisites=list(data.get("prerequisites", [])),
        packages=list(data.get("packages", [])),
        aws_permissions=list(data.get("aws_permissions", [])),
        steps=steps,
        validate=data.get("validate"),
        cleanup_local=cleanup.get("local"),
        cleanup_aws=cleanup.get("aws"),
        expected_output=str(data.get("expected_output", "")).strip(),
        raw=data,
    )


def discover_labs(root: Path | None = None) -> list[Exercise]:
    base = (root or content_root()) / "labs"
    return [_load_manifest(p, "lab") for p in sorted(base.glob("domain-*/*/lab.yaml"))]


def discover_projects(root: Path | None = None) -> list[Exercise]:
    base = (root or content_root()) / "projects"
    return [_load_manifest(p, "project") for p in sorted(base.glob("*/project.yaml"))]


def find_exercise(exercise_id: str, root: Path | None = None) -> Exercise:
    key = exercise_id.strip().upper()
    if key.isdigit():
        key = f"P{int(key)}"
    for exercise in discover_labs(root) + discover_projects(root):
        if exercise.id.upper() == key:
            return exercise
    raise KeyError(f"Unknown lab or project {exercise_id!r}. Run `aws-ml-course labs` to list them.")


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------

@dataclass
class RunResult:
    step: str
    command: str
    returncode: int
    output: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def render_command(command: str, settings: Settings) -> str:
    """Substitute placeholders and pin `python` to the course interpreter."""
    rendered = command.format(
        prefix=settings.resource_prefix,
        region=settings.aws_region,
        profile=settings.aws_profile or "default",
        python=shlex.quote(sys.executable),
    )
    if rendered.startswith("python ") or rendered == "python":
        rendered = shlex.quote(sys.executable) + rendered[len("python"):]
    return rendered


def step_environment(settings: Settings, aws: bool) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["MLA_RESOURCE_PREFIX"] = settings.resource_prefix
    if aws:
        if settings.aws_profile:
            env["AWS_PROFILE"] = settings.aws_profile
        env.setdefault("AWS_REGION", settings.aws_region)
        env.setdefault("AWS_DEFAULT_REGION", settings.aws_region)
        env["MLA_AWS_CONFIRMED"] = "1"  # scripts refuse AWS calls without this
    else:
        # Make it impossible for a local step to reach AWS by accident.
        env.pop("MLA_AWS_CONFIRMED", None)
    return env


def run_command(
    command: str,
    cwd: Path,
    settings: Settings,
    aws: bool = False,
    echo: Callable[[str], None] | None = None,
    timeout: int = 1800,
) -> RunResult:
    rendered = render_command(command, settings)
    proc = subprocess.Popen(
        rendered,
        shell=True,
        cwd=cwd,
        env=step_environment(settings, aws),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        lines.append(line)
        if echo:
            echo(line.rstrip("\n"))
    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        returncode = 124
        lines.append(f"\n[timed out after {timeout}s]\n")
    return RunResult("", rendered, returncode, "".join(lines))
