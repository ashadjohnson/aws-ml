"""Optional Claude integration.

Nothing in the course requires Claude. When the ``claude`` CLI (Claude Code)
is installed, these helpers send a focused prompt to it in non-interactive
print mode (``claude -p``). When it is not installed, the prompt is written to
a Markdown file you can paste into any assistant.

Three mechanisms are provided:

* ``explain``   – explain a lesson (or one section of it) at a chosen depth.
* ``review``    – review your lab implementation against the lab's objectives
                  and the latest validation output.
* ``questions`` – generate additional *unofficial* practice questions in the
                  course YAML schema; they are validated before being saved to
                  ``assessments/question-bank/generated/``.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

from .assessments import QuestionBankError, Question, _validate, bank_directory
from .configuration import data_dir
from .curriculum import Course, Lesson
from .labs import Exercise
from .lessons import ParsedLesson

MAX_FILE_CHARS = 12_000
REVIEWABLE_SUFFIXES = {".py", ".tf", ".json", ".yaml", ".yml", ".sh", ".sql", ".md"}


def claude_cli() -> str | None:
    return shutil.which("claude")


def prompts_dir() -> Path:
    path = data_dir() / "claude-prompts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_prompt(name: str, prompt: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = prompts_dir() / f"{stamp}-{name}.md"
    path.write_text(prompt, encoding="utf-8")
    return path


def run_claude(prompt: str, cwd: Path | None = None, timeout: int = 600) -> str:
    cli = claude_cli()
    if not cli:
        raise FileNotFoundError("The `claude` CLI is not installed.")
    proc = subprocess.run(
        [cli, "-p", prompt], cwd=cwd, capture_output=True, text=True, timeout=timeout
    )
    if proc.returncode != 0:
        raise RuntimeError(f"claude exited with {proc.returncode}: {proc.stderr.strip()[:500]}")
    return proc.stdout


# --------------------------------------------------------------------------
# Prompt builders
# --------------------------------------------------------------------------

def explain_prompt(lesson: Lesson, parsed: ParsedLesson, section: int | None, level: str, question: str) -> str:
    if section:
        s = parsed.section(section)
        content = f"## {s.number}. {s.title}\n\n{s.body}"
        focus = f"section {s.number} ({s.title})"
    else:
        content = "\n\n".join(f"## {s.number}. {s.title}\n\n{s.body}" for s in parsed.sections[:12])
        focus = "the whole lesson"
    ask = question or f"Explain {focus} so that I can apply it on the job and in the exam."
    return f"""You are a senior AWS machine learning engineer tutoring a learner for the
AWS Certified Machine Learning Engineer - Associate exam (MLA-C02; the course
also keeps the depth of the retired MLA-C01 exam).

Lesson: {lesson.id} - {lesson.title}
Exam task statements: {', '.join(lesson.tasks)}
Learner level: {level}

Learner request: {ask}

Rules:
- Ground every AWS claim in current AWS documentation; say so when unsure.
- Distinguish what the exam requires from advanced/industry practice.
- Use one concrete worked example and finish with two self-check questions
  (answers hidden under a "Answers" heading at the end).

Lesson content:
---
{content}
---
"""


def _collect_files(directory: Path) -> list[tuple[str, str]]:
    files = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix not in REVIEWABLE_SUFFIXES:
            continue
        if any(part in {"output", ".terraform", "__pycache__"} for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        files.append((str(path.relative_to(directory)), text[:MAX_FILE_CHARS]))
    return files


def review_prompt(exercise: Exercise, last_validation: str) -> str:
    listing = "\n\n".join(f"### {name}\n```\n{text}\n```" for name, text in _collect_files(exercise.directory))
    objectives = "\n".join(f"- {o}" for o in exercise.objectives)
    return f"""Review my implementation of the hands-on lab {exercise.id}: {exercise.title}.

Lab objectives:
{objectives}

Most recent validation output:
```
{last_validation or '(not validated yet)'}
```

Please review as a senior ML engineer:
1. Does the implementation meet each objective? Quote file/line evidence.
2. Correctness bugs, data leakage, or ML methodology problems.
3. AWS security (least privilege, encryption, no hardcoded credentials) and
   cost risks (resources that could be left running).
4. What the exam would expect me to know about this lab's topic.
Do not rewrite the whole lab; give specific, prioritised suggestions.

Lab files:
{listing}
"""


QUESTION_SCHEMA_EXAMPLE = """questions:
  - id: GEN-D1-001
    domain: D1
    task: "1.2"
    objective: One sentence learning objective
    topic: feature-engineering
    services: [SageMaker Data Wrangler]
    difficulty: medium            # easy | medium | hard
    type: scenario                # multiple-choice | multiple-response | scenario | architecture | troubleshooting
    lessons: [D1-L06]
    question: |
      Scenario text ending in a question.
    options:
      A: ...
      B: ...
      C: ...
      D: ...
    answer: [B]                   # 2+ letters and 5+ options for multiple-response
    explanation: |
      Why the answer is correct.
    why_wrong:
      A: Why A is wrong.
      C: Why C is wrong.
      D: Why D is wrong.
    concept: |
      The underlying engineering concept.
    references:
      - https://docs.aws.amazon.com/...
"""


def questions_prompt(course: Course, scope_label: str, scope_hint: str, count: int, existing: list[Question]) -> str:
    sample_stems = "\n".join(f"- {q.question.splitlines()[0][:110]}" for q in existing[:25])
    return f"""Write {count} new UNOFFICIAL AWS-style practice questions for the AWS Certified
Machine Learning Engineer - Associate exam (MLA-C02; include MLA-C01 skills).

Scope: {scope_label} ({scope_hint})

Requirements:
- Scenario-driven, realistic, one unambiguous best answer (or exactly the
  stated number for multiple-response). Plausible distractors.
- Use current AWS service names (e.g. "Amazon SageMaker AI", "Amazon Data Firehose").
- Every wrong option needs a why_wrong entry. Include 1-3 docs.aws.amazon.com references.
- Do not copy real exam questions. Avoid duplicating these existing stems:
{sample_stems}

Output ONLY YAML (no prose, no code fences) matching exactly this schema:
{QUESTION_SCHEMA_EXAMPLE}
"""


def parse_generated_questions(text: str, existing_ids: set[str], domain_hint: str | None) -> list[dict]:
    """Extract YAML from Claude's reply, validate each question, and assign safe ids."""
    cleaned = re.sub(r"^```(?:yaml)?\s*|\s*```\s*$", "", text.strip(), flags=re.MULTILINE)
    data = yaml.safe_load(cleaned) or {}
    raw_questions = data.get("questions", []) if isinstance(data, dict) else []
    accepted = []
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    for n, raw in enumerate(raw_questions, 1):
        if not isinstance(raw, dict):
            continue
        domain = str(raw.get("domain") or domain_hint or "D1").upper()
        raw["id"] = f"GEN-{domain}-{stamp}-{n:02d}"
        raw["source"] = "generated-unofficial"
        try:
            _validate(raw, "generated")
        except QuestionBankError:
            continue
        if raw["id"] in existing_ids:
            continue
        accepted.append(raw)
    return accepted


def save_generated(questions: list[dict]) -> Path:
    directory = bank_directory() / "generated"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"generated-{datetime.now().strftime('%Y%m%d-%H%M%S')}.yaml"
    header = "# Generated with `aws-ml-course claude questions`. Unofficial practice questions; review before trusting.\n"
    path.write_text(header + yaml.safe_dump({"questions": questions}, sort_keys=False, allow_unicode=True))
    return path
