"""End-to-end CLI tests: every command runs against an isolated data directory."""
import re

import pytest
from typer.testing import CliRunner

from aws_ml_course import __version__, cli
from aws_ml_course import assessments as qa

runner = CliRunner()


def run(*args, input=None):
    result = runner.invoke(cli.app, list(args), input=input, catch_exceptions=False)
    return result


class Examinee:
    """Answers whatever question was rendered last, correctly or wrongly, and records the prompts it saw."""

    def __init__(self, monkeypatch, correct=True):
        self.current = None
        self.correct = correct
        self.prompts = []
        original = qa.render_question

        def spy(console, q, *a, **kw):
            self.current = q
            return original(console, q, *a, **kw)

        monkeypatch.setattr(qa, "render_question", spy)
        monkeypatch.setattr(cli, "ask", self.ask)

    def ask(self, prompt, default=None):
        self.prompts.append(prompt)
        if prompt in ("Answer", "Your answer"):
            q = self.current
            letters = list(q.answer)
            if not self.correct:
                if q.is_ordering:
                    letters = letters[::-1]
                else:
                    wrong = [o for o in q.options if o not in q.answer]
                    letters = (wrong + letters)[: len(q.answer)]
            return "".join(letters)
        if prompt.startswith("Enter a question number"):
            return "submit"
        if prompt.startswith("Review explanations"):
            return "w"
        return default or ""


def test_version_and_help():
    assert __version__ in run("--version").output
    out = run("--help").output
    for command in ("syllabus", "lesson", "lab", "quiz", "exam", "progress", "doctor", "weak-areas"):
        assert command in out


def test_syllabus_and_modules():
    out = run("syllabus").output
    assert "D1" in out and "28%" in out and "D1-L01" in out
    assert "D2-L01" in run("syllabus", "--domain", "D2").output
    assert run("modules").exit_code == 0


def test_lesson_print_and_completion():
    result = run("lesson", "D1-L01", "--all")
    assert result.exit_code == 0 and "D1-L01" in result.output
    assert run("lesson", "D1-L01", "--complete").exit_code == 0
    assert "1/" in run("progress").output or "D1" in run("progress").output
    assert run("lesson", "NOPE").exit_code != 0


def test_labs_and_projects_listing():
    out = run("labs").output
    assert "D1-L01-LAB" in out
    assert "P5" in run("projects").output
    assert "Objectives" in run("lab", "info", "D1-L01-LAB").output or run("lab", "info", "D1-L01-LAB").exit_code == 0


def test_quiz_records_answers_and_feeds_review(monkeypatch):
    who = Examinee(monkeypatch, correct=False)
    result = run("quiz", "D2", "-n", "4", "--seed", "3")
    assert result.exit_code == 0 and "Score: 0/4" in result.output
    hist = run("history").output
    assert "quiz" in hist.lower()
    assert "Your answer" in who.prompts
    weak = run("weak-areas").output
    assert weak.strip()


def test_quiz_all_correct(monkeypatch):
    Examinee(monkeypatch, correct=True)
    assert "Score: 5/5" in run("quiz", "1.1", "-n", "5", "--seed", "1").output


def test_exam_hides_answers_until_submit_and_scores(monkeypatch):
    who = Examinee(monkeypatch, correct=True)
    result = run("exam", "-n", "8", "--seed", "4")
    assert result.exit_code == 0
    # Answers are collected first; the review screen comes before any explanation.
    assert who.prompts.count("Answer") == 8
    assert who.prompts.index("Enter a question number to revisit, or 'submit'") > who.prompts.index("Answer")
    assert "1000" in result.output
    assert "unofficial" in result.output.lower()


def test_domain_exam(monkeypatch):
    Examinee(monkeypatch, correct=False)
    result = run("exam", "--domain", "D4", "-n", "6", "--seed", "2")
    assert result.exit_code == 0 and "100" in result.output


def test_progress_explain_and_readiness_after_answers(monkeypatch):
    assert "Not assessed" in run("progress").output
    Examinee(monkeypatch, correct=True)
    run("quiz", "-n", "12", "--seed", "9")
    assert "Not assessed" not in run("progress").output
    out = run("progress", "--explain").output
    assert re.search(r"0\.75|75 ?%", out)


def test_doctor_config_resources():
    assert run("doctor").exit_code == 0
    assert "quiz_questions" in run("config").output
    assert run("config", "set", "quiz_questions", "7").exit_code == 0
    assert run("config", "get", "quiz_questions").output.strip() == "7"
    assert run("config", "set", "nope", "1").exit_code != 0
    assert "docs.aws.amazon.com" in run("resources").output


def test_reset_requires_confirmation():
    run("lesson", "D1-L01", "--complete")
    assert "Cancelled" in run("reset", input="no\n").output
    assert run("reset", "--yes").exit_code == 0


def test_lab_run_without_aws_skips_aws_steps(tmp_path):
    result = run("lab", "run", "D4-L03-LAB")
    assert result.exit_code == 0
    assert "skip" in result.output.lower()


def test_claude_print_only_needs_no_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = run("claude", "explain", "D1-L01", "--print-only")
    assert result.exit_code == 0 and "D1-L01" in result.output
