"""Small helpers shared by lab and project scripts.

Lab scripts run with the course interpreter (``aws-ml-course lab run``), so
they can ``from aws_ml_course.labkit import ...``. Everything here is local
and side-effect free except :func:`aws_client`, which refuses to create a
client unless the learner confirmed the AWS step.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable

from .aws import AwsNotConfirmed, require_aws_confirmation, tags_list

OUTPUT = Path("output")


def out(*parts: str) -> Path:
    """Path under the lab's ``output/`` directory (created on demand)."""
    path = OUTPUT.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path | str, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=_json_default) + "\n")
    return path


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def _json_default(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def heading(text: str) -> None:
    print(f"\n== {text} ==")


def table(rows: Iterable[dict], columns: list[str] | None = None, floatfmt: str = ".4f") -> None:
    rows = list(rows)
    if not rows:
        print("(no rows)")
        return
    columns = columns or list(rows[0])

    def fmt(v: Any) -> str:
        return format(v, floatfmt) if isinstance(v, float) else str(v)

    widths = {c: max(len(c), *(len(fmt(r.get(c, ""))) for r in rows)) for c in columns}
    print("  ".join(c.ljust(widths[c]) for c in columns))
    print("  ".join("-" * widths[c] for c in columns))
    for r in rows:
        print("  ".join(fmt(r.get(c, "")).ljust(widths[c]) for c in columns))


class Checks:
    """Collects validation results and exits non-zero if any failed.

    Usage in ``validate.py``::

        checks = Checks("D1-L01-LAB")
        checks.require(path.exists(), "partitioned Parquet written", hint="run step 2")
        checks.finish()
    """

    def __init__(self, lab_id: str) -> None:
        self.lab_id = lab_id
        self.passed: list[str] = []
        self.failed: list[tuple[str, str]] = []

    def require(self, condition: bool, description: str, hint: str = "") -> bool:
        if condition:
            self.passed.append(description)
            print(f"  PASS  {description}")
        else:
            self.failed.append((description, hint))
            print(f"  FAIL  {description}" + (f"  -> {hint}" if hint else ""))
        return bool(condition)

    def file(self, path: Path | str, description: str | None = None, hint: str = "") -> bool:
        path = Path(path)
        return self.require(path.exists() and path.stat().st_size > 0,
                            description or f"{path} exists", hint or "run the lab steps first: aws-ml-course lab run")

    def finish(self) -> None:
        total = len(self.passed) + len(self.failed)
        print(f"\n{self.lab_id}: {len(self.passed)}/{total} checks passed")
        sys.exit(0 if not self.failed else 1)


def clean_outputs(extra: Iterable[str] = ()) -> None:
    """Remove generated local files (``output/`` plus any extra paths)."""
    removed = []
    for name in ["output", *extra]:
        p = Path(name)
        if p.is_dir():
            shutil.rmtree(p)
            removed.append(name + "/")
        elif p.exists():
            p.unlink()
            removed.append(name)
    print("Removed: " + (", ".join(removed) if removed else "nothing to remove"))


def resource_prefix() -> str:
    return os.environ.get("MLA_RESOURCE_PREFIX", "mla-academy")


def aws_client(service: str, summary: str, resources: list[str], destructive: bool = False):
    """Return a boto3 client after the learner confirmed the AWS action."""
    require_aws_confirmation(summary, resources, destructive=destructive)
    import boto3

    return boto3.client(service)


def aws_guard(main) -> int:
    """Run ``main()`` and turn a refused confirmation into a clean exit code."""
    try:
        main()
        return 0
    except AwsNotConfirmed as exc:
        print(f"Not run: {exc}")
        return 2


def logistic_regression(C: float = 1.0, l1: bool = False, **kwargs):
    """LogisticRegression that works on scikit-learn before and after the 1.8+ API change.

    Newer releases replace ``C``/``penalty`` with ``alpha`` (= 1/C) and ``l1_ratio``.
    The lessons use the classic ``C`` notation; this helper translates it.
    """
    import inspect

    from sklearn.linear_model import LogisticRegression

    kwargs.setdefault("max_iter", 2000)
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / C, l1_ratio=1.0 if l1 else 0.0, **kwargs)
    if l1:
        return LogisticRegression(C=C, penalty="l1", solver=kwargs.pop("solver", "liblinear"), **kwargs)
    return LogisticRegression(C=C, **kwargs)


def terraform(workdir: Path | str, *args: str, variables: dict[str, str] | None = None) -> None:
    """Run a Terraform command in ``workdir``; raises SystemExit if Terraform is missing or fails."""
    import subprocess

    exe = shutil.which("terraform")
    if not exe:
        raise SystemExit("Terraform is not installed (https://developer.hashicorp.com/terraform/install). "
                         "This step is [Advanced] and optional.")
    cmd = [exe, *args]
    for key, value in (variables or {}).items():
        cmd += ["-var", f"{key}={value}"]
    print("$ " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(workdir))
    if result.returncode != 0:
        raise SystemExit(f"terraform {args[0]} failed with exit code {result.returncode}")


def train_sklearn_in_container(role: str, bucket: str, key_prefix: str, train_csv: Path | str,
                               hyperparameters: dict[str, str], base_job_name: str, session=None):
    """Train with the SageMaker scikit-learn container that will also serve the model ("train where you serve").

    A model pickled by your local scikit-learn cannot be loaded by the 1.2 serving container, so AWS steps
    fit the model in the container with ``container_scripts/sklearn_train.py``. Billable: one short training
    job (about $0.01 on ml.m5.large). Returns the fitted SageMaker estimator; call ``create_model(...)``.
    """
    try:
        from sagemaker.inputs import TrainingInput
        from sagemaker.session import Session
        from sagemaker.sklearn.estimator import SKLearn
    except ImportError:
        raise SystemExit("Install the SageMaker SDK: uv sync --extra sagemaker")
    from .container_scripts import DIRECTORY, SKLEARN_FRAMEWORK_VERSION

    session = session or Session(default_bucket=bucket)
    uri = session.upload_data(str(train_csv), bucket=bucket, key_prefix=f"{key_prefix}/train")
    est = SKLearn(entry_point="sklearn_train.py", source_dir=str(DIRECTORY), framework_version=SKLEARN_FRAMEWORK_VERSION,
                  role=role, instance_type="ml.m5.large", instance_count=1, base_job_name=base_job_name,
                  output_path=f"s3://{bucket}/{key_prefix}/models", hyperparameters=hyperparameters,
                  sagemaker_session=session, tags=tags_list({}))
    est.fit({"train": TrainingInput(uri, content_type="text/csv")})
    return est


__all__ = [
    "Checks", "OUTPUT", "aws_client", "logistic_regression", "aws_guard", "clean_outputs", "heading", "out", "read_json",
    "resource_prefix", "table", "tags_list", "terraform", "train_sklearn_in_container", "write_json",
]


if __name__ == "__main__":  # `python -m aws_ml_course.labkit clean [paths...]`
    if len(sys.argv) >= 2 and sys.argv[1] == "clean":
        clean_outputs(sys.argv[2:])
    else:
        print("usage: python -m aws_ml_course.labkit clean [extra paths]")
