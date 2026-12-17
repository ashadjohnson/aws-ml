"""The guardrails that keep the course from touching AWS without explicit consent."""
import io

import pytest

from aws_ml_course import aws, labkit
from aws_ml_course.aws import AwsNotConfirmed


class FakeStdin(io.StringIO):
    def __init__(self, text="", tty=False):
        super().__init__(text)
        self._tty = tty

    def isatty(self):
        return self._tty


def test_refuses_without_tty_or_env(monkeypatch):
    monkeypatch.setattr("sys.stdin", FakeStdin())
    with pytest.raises(AwsNotConfirmed):
        aws.require_aws_confirmation("Create bucket", ["bucket"])


def test_env_flag_set_by_cli_allows_non_destructive(monkeypatch):
    monkeypatch.setattr("sys.stdin", FakeStdin())
    monkeypatch.setenv("MLA_AWS_CONFIRMED", "1")
    aws.require_aws_confirmation("Create bucket", ["bucket"])  # no exception


def test_env_flag_never_covers_deletes(monkeypatch):
    monkeypatch.setattr("sys.stdin", FakeStdin())
    monkeypatch.setenv("MLA_AWS_CONFIRMED", "1")
    with pytest.raises(AwsNotConfirmed):
        aws.require_aws_confirmation("Delete bucket", ["bucket"], destructive=True)


def test_interactive_delete_needs_the_word_delete(monkeypatch):
    monkeypatch.setattr("sys.stdin", FakeStdin(tty=True))
    for reply, allowed in (("yes", False), ("delete", True)):
        monkeypatch.setattr(aws, "confirm_action",
                            lambda summary, resources, phrase="yes", r=reply: r == phrase)
        if allowed:
            aws.require_aws_confirmation("Delete", ["x"], destructive=True)
        else:
            with pytest.raises(AwsNotConfirmed):
                aws.require_aws_confirmation("Delete", ["x"], destructive=True)


def test_confirm_action_exact_phrase():
    out = []
    assert aws.confirm_action("s", ["r"], ask=lambda p: " yes ", out=out.append)
    assert not aws.confirm_action("s", ["r"], ask=lambda p: "y", out=out.append)
    assert not aws.confirm_action("s", ["r"], ask=lambda p: "YES", out=out.append)
    assert any("r" in line for line in out)


def test_tags_identify_course_resources():
    tags = {t["Key"]: t["Value"] for t in aws.tags_list({"Lab": "D1-L01"})}
    assert tags["Project"] == "mla-academy" and tags["ManagedBy"] == "aws-ml-course" and tags["Lab"] == "D1-L01"


def test_aws_guard_turns_refusal_into_exit_code_2(capsys):
    def refuse():
        raise AwsNotConfirmed("nope")

    assert labkit.aws_guard(refuse) == 2
    assert "Not run" in capsys.readouterr().out
    assert labkit.aws_guard(lambda: None) == 0


def test_aws_client_asks_before_creating_client(monkeypatch):
    monkeypatch.setattr("sys.stdin", FakeStdin())
    with pytest.raises(AwsNotConfirmed):
        labkit.aws_client("s3", "Create", ["bucket"])


def test_no_hardcoded_credentials_in_repo():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    pattern = re.compile(r"AKIA[0-9A-Z]{16}|aws_secret_access_key\s*=\s*['\"][^'\"]{20,}")
    hits = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix in {".py", ".yaml", ".yml", ".md", ".tf", ".json", ".toml"} \
                and not any(p in path.parts for p in (".venv", "output", ".git", "node_modules")):
            if pattern.search(path.read_text(errors="ignore")):
                hits.append(str(path.relative_to(root)))
    assert hits == []
