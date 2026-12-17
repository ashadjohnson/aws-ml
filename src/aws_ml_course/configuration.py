"""Configuration and path resolution.

Two kinds of location matter:

* The *content root*: the directory holding ``curriculum/``, ``labs/``,
  ``assessments/`` and ``projects/``. In an editable install that is the
  repository checkout; in a wheel install it is the ``content`` directory that
  hatch force-includes inside the package. ``AWS_ML_COURSE_HOME`` overrides both.
* The *data directory*: where the learner's SQLite progress database and YAML
  configuration live. Defaults to ``$XDG_DATA_HOME/aws-ml-course`` (or
  ``~/.local/share/aws-ml-course``) and can be overridden with
  ``AWS_ML_COURSE_DATA``.

No AWS credentials are ever stored here. AWS access uses the standard boto3
credential chain (environment, ``~/.aws/config`` profiles, SSO, instance role);
the config only records which *profile name* and *region* to use.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
SYLLABUS_RELATIVE = Path("curriculum") / "syllabus.yaml"


class ContentNotFoundError(RuntimeError):
    """Raised when the course content directory cannot be located."""


def _is_content_root(path: Path) -> bool:
    return (path / SYLLABUS_RELATIVE).is_file()


def content_root() -> Path:
    """Locate the course content root.

    Resolution order: ``AWS_ML_COURSE_HOME`` -> repository checkout (editable
    install, found by walking up from the package) -> packaged content.
    """
    override = os.environ.get("AWS_ML_COURSE_HOME")
    if override:
        path = Path(override).expanduser().resolve()
        if _is_content_root(path):
            return path
        raise ContentNotFoundError(
            f"AWS_ML_COURSE_HOME={override} does not contain {SYLLABUS_RELATIVE}"
        )
    for parent in [PACKAGE_DIR, *PACKAGE_DIR.parents]:
        if _is_content_root(parent):
            return parent
    packaged = PACKAGE_DIR / "content"
    if _is_content_root(packaged):
        return packaged
    raise ContentNotFoundError(
        "Could not find the course content (curriculum/syllabus.yaml). "
        "Run from a repository checkout or set AWS_ML_COURSE_HOME."
    )


def data_dir() -> Path:
    override = os.environ.get("AWS_ML_COURSE_DATA")
    if override:
        path = Path(override).expanduser()
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        path = Path(base) / "aws-ml-course"
    path.mkdir(parents=True, exist_ok=True)
    return path


def database_path() -> Path:
    return data_dir() / "progress.sqlite3"


def config_path() -> Path:
    return data_dir() / "config.yaml"


@dataclass
class Settings:
    """User-editable settings. Every field can be changed with ``aws-ml-course config set``."""

    aws_profile: str = ""  # empty -> boto3 default credential chain
    aws_region: str = "us-east-1"
    resource_prefix: str = "mla-academy"  # prefix for any AWS resource a lab creates
    quiz_questions: int = 10
    exam_questions: int = 20  # `exam` without --full
    full_exam_questions: int = 65
    full_exam_minutes: int = 130
    show_timer: bool = True
    claude_enabled: bool = True  # only used if the `claude` CLI is installed
    confirm_billable: bool = True  # cannot be disabled for deletes; see aws.py
    extra: dict[str, Any] = field(default_factory=dict)

    # Keys that `config set` may change, with their types.
    @classmethod
    def editable_keys(cls) -> dict[str, type]:
        return {
            "aws_profile": str,
            "aws_region": str,
            "resource_prefix": str,
            "quiz_questions": int,
            "exam_questions": int,
            "full_exam_questions": int,
            "full_exam_minutes": int,
            "show_timer": bool,
            "claude_enabled": bool,
            "confirm_billable": bool,
        }


def _coerce(value: str, typ: type) -> Any:
    if typ is bool:
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on", "y"}:
            return True
        if lowered in {"0", "false", "no", "off", "n"}:
            return False
        raise ValueError(f"Expected a boolean (true/false), got {value!r}")
    if typ is int:
        number = int(value)
        if number <= 0:
            raise ValueError("Value must be a positive integer")
        return number
    return value


def load_settings() -> Settings:
    path = config_path()
    if not path.exists():
        return Settings()
    raw = yaml.safe_load(path.read_text()) or {}
    known = Settings.editable_keys()
    kwargs = {k: v for k, v in raw.items() if k in known}
    extra = {k: v for k, v in raw.items() if k not in known and k != "extra"}
    settings = Settings(**kwargs)
    settings.extra = extra
    return settings


def save_settings(settings: Settings) -> Path:
    data = asdict(settings)
    extra = data.pop("extra", {}) or {}
    data.update(extra)
    path = config_path()
    path.write_text(yaml.safe_dump(data, sort_keys=True))
    return path


def set_setting(key: str, value: str) -> Settings:
    keys = Settings.editable_keys()
    if key not in keys:
        raise KeyError(f"Unknown setting {key!r}. Valid keys: {', '.join(sorted(keys))}")
    if key in {"aws_profile"} and any(tok in value.lower() for tok in ("akia", "secret", "token")):
        raise ValueError("aws_profile is a profile *name*; never store credentials in the course config.")
    settings = load_settings()
    setattr(settings, key, _coerce(value, keys[key]))
    save_settings(settings)
    return settings
