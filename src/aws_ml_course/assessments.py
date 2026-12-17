"""Question bank, question selection, scoring, and the interactive quiz/exam runner.

Every question in the bank is an *unofficial, AWS-style practice question*
written for this course. None are taken from a real exam.
"""

from __future__ import annotations

import math
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import yaml
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from .configuration import content_root
from .curriculum import Course, normalize_domain_id
from .database import Database

UNOFFICIAL_NOTICE = (
    "Unofficial AWS-style practice questions written for this course. "
    "They are not taken from, and do not reproduce, the real MLA-C02 or MLA-C01 exams."
)

QUESTION_TYPES = {"multiple-choice", "multiple-response", "scenario", "architecture", "troubleshooting", "ordering"}
DIFFICULTIES = {"easy", "medium", "hard"}
DIFFICULTY_ORDER = {"easy": 0, "medium": 1, "hard": 2}


class QuestionBankError(ValueError):
    pass


@dataclass(frozen=True)
class Question:
    id: str
    domain: str
    task: str
    objective: str
    topic: str
    services: tuple[str, ...]
    difficulty: str
    type: str
    lessons: tuple[str, ...]
    question: str
    options: dict[str, str]
    answer: tuple[str, ...]
    explanation: str
    why_wrong: dict[str, str]
    concept: str
    references: tuple[str, ...]
    source: str = "course"

    @property
    def is_ordering(self) -> bool:
        return self.type == "ordering"

    @property
    def is_multi(self) -> bool:
        return not self.is_ordering and len(self.answer) > 1

    @property
    def format_label(self) -> str:
        if self.is_ordering:
            return f"Ordering: enter all {len(self.options)} letters in the correct order (e.g. {''.join(sorted(self.options))[::-1]})"
        if self.is_multi:
            return f"Multiple response: choose {len(self.answer)}"
        return "Multiple choice: choose 1"

    def check(self, selected: Iterable[str]) -> bool:
        chosen = [s.upper() for s in selected]
        if self.is_ordering:
            return tuple(chosen) == self.answer
        return sorted(set(chosen)) == sorted(self.answer)


# --------------------------------------------------------------------------
# Loading & validation
# --------------------------------------------------------------------------

def _validate(raw: dict, origin: str) -> Question:
    required = ["id", "domain", "task", "topic", "difficulty", "type", "question", "options", "answer", "explanation"]
    missing = [key for key in required if key not in raw]
    if missing:
        raise QuestionBankError(f"{origin}: question {raw.get('id', '?')} missing fields {missing}")
    qid = str(raw["id"])
    options = {str(k).upper(): str(v).strip() for k, v in raw["options"].items()}
    answer = tuple(str(a).upper() for a in (raw["answer"] if isinstance(raw["answer"], list) else [raw["answer"]]))
    qtype = raw["type"]
    if qtype not in QUESTION_TYPES:
        raise QuestionBankError(f"{qid}: unknown type {qtype!r}")
    if raw["difficulty"] not in DIFFICULTIES:
        raise QuestionBankError(f"{qid}: unknown difficulty {raw['difficulty']!r}")
    if len(options) < 3:
        raise QuestionBankError(f"{qid}: needs at least 3 options")
    unknown = [a for a in answer if a not in options]
    if unknown:
        raise QuestionBankError(f"{qid}: answer {unknown} not among options {sorted(options)}")
    if qtype == "ordering":
        if sorted(answer) != sorted(options):
            raise QuestionBankError(f"{qid}: ordering answer must list every option exactly once")
    else:
        if len(set(answer)) != len(answer):
            raise QuestionBankError(f"{qid}: duplicate answers")
        if qtype == "multiple-response" and len(answer) < 2:
            raise QuestionBankError(f"{qid}: multiple-response questions need 2+ answers")
        if len(answer) > 1 and len(options) < 5:
            raise QuestionBankError(f"{qid}: multiple-response questions need 5+ options (exam format)")
    why_wrong = {str(k).upper(): str(v).strip() for k, v in (raw.get("why_wrong") or {}).items()}
    if qtype != "ordering":
        wrong_options = set(options) - set(answer)
        missing_why = wrong_options - set(why_wrong)
        if missing_why:
            raise QuestionBankError(f"{qid}: why_wrong missing for options {sorted(missing_why)}")
    return Question(
        id=qid,
        domain=normalize_domain_id(str(raw["domain"])),
        task=str(raw["task"]),
        objective=str(raw.get("objective", "")).strip(),
        topic=str(raw["topic"]),
        services=tuple(raw.get("services", [])),
        difficulty=raw["difficulty"],
        type=qtype,
        lessons=tuple(raw.get("lessons", [])),
        question=str(raw["question"]).strip(),
        options=options,
        answer=answer,
        explanation=str(raw["explanation"]).strip(),
        why_wrong=why_wrong,
        concept=str(raw.get("concept", "")).strip(),
        references=tuple(raw.get("references", [])),
        source=str(raw.get("source", "course")),
    )


def bank_directory(root: Path | None = None) -> Path:
    return (root or content_root()) / "assessments" / "question-bank"


def load_bank(root: Path | None = None, include_generated: bool = True) -> list[Question]:
    directory = bank_directory(root)
    files = sorted(directory.glob("*.yaml"))
    if include_generated:
        files += sorted((directory / "generated").glob("*.yaml"))
    questions: list[Question] = []
    seen: set[str] = set()
    for path in files:
        data = yaml.safe_load(path.read_text()) or {}
        for raw in data.get("questions", []):
            q = _validate(raw, path.name)
            if q.id in seen:
                raise QuestionBankError(f"Duplicate question id {q.id} in {path.name}")
            seen.add(q.id)
            questions.append(q)
    return questions


def load_blueprint(kind: str, name: str, root: Path | None = None) -> dict:
    folder = "full-exams" if kind == "full" else "domain-exams"
    path = (root or content_root()) / "assessments" / folder / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"No exam blueprint {path}")
    return yaml.safe_load(path.read_text())


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

@dataclass
class Scope:
    label: str
    predicate: Callable[[Question], bool]


def resolve_scope(value: str | None, course: Course) -> Scope:
    """Interpret a quiz scope: none, D1, 1.2 (task), D1-L03 (lesson), or a topic slug."""
    if not value or value.lower() in {"all", "any"}:
        return Scope("All domains", lambda q: True)
    text = value.strip()
    upper = text.upper()
    if re.fullmatch(r"D?[1-4]", upper) or upper.startswith("DOMAIN"):
        domain = course.domain(upper)
        return Scope(f"Domain {domain.number}: {domain.title}", lambda q, d=domain.id: q.domain == d)
    if re.fullmatch(r"[1-4]\.[1-3]", text):
        ts = course.task_statement(text)
        return Scope(f"Task {ts.id}: {ts.title}", lambda q, t=ts.id: q.task == t)
    if re.fullmatch(r"D[1-4]-L\d{2}", upper):
        lesson = course.lesson(upper)

        def in_lesson(q: Question, lesson=lesson) -> bool:
            return lesson.id in q.lessons or (q.topic in lesson.topics and q.domain == lesson.domain_id)

        return Scope(f"Lesson {lesson.id}: {lesson.title}", in_lesson)
    topic = text.lower()
    return Scope(f"Topic: {topic}", lambda q, t=topic: q.topic == t or t in (s.lower() for s in q.services))


def allocate_by_weight(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Largest-remainder allocation of `total` questions across domains by exam weight."""
    weight_sum = sum(weights.values())
    raw = {k: total * w / weight_sum for k, w in weights.items()}
    counts = {k: math.floor(v) for k, v in raw.items()}
    remainder = total - sum(counts.values())
    for key in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[:remainder]:
        counts[key] += 1
    return counts


def _priority(question: Question, history: dict[str, bool] | None) -> float:
    """Adaptive weighting: unseen and previously-missed questions are favoured."""
    if not history or question.id not in history:
        return 3.0
    return 4.0 if not history[question.id] else 1.0


def weighted_sample(
    pool: list[Question], k: int, rng: random.Random, history: dict[str, bool] | None = None
) -> list[Question]:
    pool = list(pool)
    chosen: list[Question] = []
    k = min(k, len(pool))
    for _ in range(k):
        weights = [_priority(q, history) for q in pool]
        idx = rng.choices(range(len(pool)), weights=weights, k=1)[0]
        chosen.append(pool.pop(idx))
    return chosen


def select_questions(
    bank: list[Question],
    count: int,
    rng: random.Random,
    scope: Scope | None = None,
    domain_weights: dict[str, float] | None = None,
    history: dict[str, bool] | None = None,
) -> list[Question]:
    pool = [q for q in bank if scope is None or scope.predicate(q)]
    if not pool:
        return []
    if domain_weights:
        allocation = allocate_by_weight(count, domain_weights)
        chosen: list[Question] = []
        for domain_id, n in allocation.items():
            domain_pool = [q for q in pool if q.domain == domain_id]
            chosen += weighted_sample(domain_pool, n, rng, history)
        # Backfill if a domain ran short.
        if len(chosen) < count:
            rest = [q for q in pool if q not in chosen]
            chosen += weighted_sample(rest, count - len(chosen), rng, history)
        rng.shuffle(chosen)
        return chosen
    return weighted_sample(pool, count, rng, history)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def scaled_score(correct: int, total: int) -> int:
    """Map raw percentage to an *approximate* 100-1000 scale.

    AWS uses a compensatory, equated scaled score (passing = 720) and does not
    publish the raw-to-scaled conversion. This course uses a transparent linear
    approximation: scaled = 100 + 900 * fraction_correct, so roughly 69% correct
    corresponds to 720. Treat it as a readiness signal, not a prediction.
    """
    if total == 0:
        return 100
    return int(round(100 + 900 * correct / total))


def parse_response(text: str, question: Question) -> list[str] | None:
    letters = [c for c in text.upper() if c.isalpha()]
    if not letters:
        return None
    if any(letter not in question.options for letter in letters):
        return None
    if question.is_ordering:
        return letters if len(letters) == len(question.options) and len(set(letters)) == len(letters) else None
    unique = sorted(set(letters))
    expected = len(question.answer)
    if len(unique) != expected:
        return None
    return unique


@dataclass
class Result:
    question: Question
    selected: list[str]
    correct: bool


@dataclass
class SessionOutcome:
    attempt_id: int | None
    results: list[Result] = field(default_factory=list)
    duration_s: int = 0
    aborted: bool = False

    @property
    def correct(self) -> int:
        return sum(r.correct for r in self.results)

    @property
    def total(self) -> int:
        return len(self.results)

    def by_domain(self) -> dict[str, tuple[int, int]]:
        agg: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in self.results:
            agg[r.question.domain][0] += int(r.correct)
            agg[r.question.domain][1] += 1
        return {k: (v[0], v[1]) for k, v in sorted(agg.items())}


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def render_question(console: Console, q: Question, number: int, total: int, flagged: bool = False) -> None:
    meta = f"[dim]{q.id} · Domain {q.domain[1:]} · Task {q.task} · {q.type} · {q.difficulty}[/dim]"
    flag = "  [yellow]⚑ flagged[/yellow]" if flagged else ""
    console.print()
    console.rule(f"Question {number} of {total}{flag}")
    console.print(meta)
    console.print(Markdown(q.question))
    console.print()
    for key in sorted(q.options):
        console.print(f"  [bold cyan]{key}.[/bold cyan] {q.options[key]}")
    console.print(f"\n[italic]{q.format_label}[/italic]")


def render_feedback(console: Console, q: Question, selected: list[str], correct: bool) -> None:
    verdict = "[bold green]Correct[/bold green]" if correct else "[bold red]Incorrect[/bold red]"
    sep = " → " if q.is_ordering else ", "
    body = [
        f"{verdict}   You chose: {sep.join(selected) or '(no answer)'}   Correct: {sep.join(q.answer)}",
        "",
        "**Why it is correct**",
        q.explanation,
    ]
    if q.why_wrong:
        body += ["", "**Why the other options are wrong**"]
        for key in sorted(q.why_wrong):
            body.append(f"- **{key}.** {q.why_wrong[key]}")
    if q.concept:
        body += ["", "**Underlying engineering concept**", q.concept]
    if q.references:
        body += ["", "**AWS documentation**"] + [f"- {ref}" for ref in q.references]
    console.print(Panel(Markdown("\n".join(body)), border_style="green" if correct else "red"))


def summary_table(outcome: SessionOutcome, course: Course) -> Table:
    table = Table(title="Score by domain", show_lines=False)
    table.add_column("Domain")
    table.add_column("Correct", justify="right")
    table.add_column("Score", justify="right")
    for domain_id, (c, t) in outcome.by_domain().items():
        domain = course.domain(domain_id)
        pct = 100 * c / t if t else 0
        colour = "green" if pct >= 75 else "yellow" if pct >= 60 else "red"
        table.add_row(f"{domain.id} {domain.short_title}", f"{c}/{t}", f"[{colour}]{pct:.0f}%[/{colour}]")
    return table


# --------------------------------------------------------------------------
# Interactive sessions
# --------------------------------------------------------------------------

InputFn = Callable[[str], str]


def history_map(db: Database) -> dict[str, bool]:
    return {qid: bool(row["is_correct"]) for qid, row in db.latest_answer_by_question().items()}


def run_quiz(
    console: Console,
    db: Database,
    questions: list[Question],
    kind: str,
    scope_label: str,
    ask: InputFn,
) -> SessionOutcome:
    """Quiz/review mode: immediate feedback after each submitted answer."""
    attempt_id = db.create_attempt(kind, scope_label)
    outcome = SessionOutcome(attempt_id)
    started = time.monotonic()
    console.print(Panel(f"[bold]{scope_label}[/bold]\n{len(questions)} questions · feedback after each answer\n"
                        f"[dim]{UNOFFICIAL_NOTICE}[/dim]\nType your answer letters, or q to stop.",
                        title=kind.title()))
    for i, q in enumerate(questions, 1):
        render_question(console, q, i, len(questions))
        while True:
            raw = ask("Your answer").strip()
            if raw.lower() in {"q", "quit", "exit"}:
                outcome.aborted = True
                break
            selected = parse_response(raw, q)
            if selected is None:
                console.print(f"[yellow]Please enter a valid response. {q.format_label}.[/yellow]")
                continue
            ok = q.check(selected)
            db.record_answer(attempt_id, q.id, q.domain, q.task, q.topic, selected, ok)
            outcome.results.append(Result(q, selected, ok))
            render_feedback(console, q, selected, ok)
            break
        if outcome.aborted:
            break
    outcome.duration_s = int(time.monotonic() - started)
    if outcome.total == 0:
        db.discard_attempt(attempt_id)
        outcome.attempt_id = None
        return outcome
    db.finish_attempt(attempt_id, outcome.total, outcome.correct, None, outcome.duration_s)
    return outcome


def run_exam(
    console: Console,
    db: Database,
    questions: list[Question],
    kind: str,
    scope_label: str,
    ask: InputFn,
    minutes: int,
    show_timer: bool = True,
) -> SessionOutcome:
    """Exam mode: no feedback until the whole exam is submitted. Supports flag/skip/review."""
    responses: dict[int, list[str]] = {}
    flagged: set[int] = set()
    started = time.monotonic()
    deadline = started + minutes * 60
    console.print(Panel(
        f"[bold]{scope_label}[/bold]\n{len(questions)} questions · {minutes} minutes · answers revealed after submission\n"
        "Commands: letters = answer · f = flag · s = skip · p = previous · r = review/submit · q = abandon\n"
        f"[dim]{UNOFFICIAL_NOTICE}[/dim]",
        title="Practice exam"))

    def remaining() -> str:
        secs = max(0, int(deadline - time.monotonic()))
        return f"{secs // 60:02d}:{secs % 60:02d}"

    i = 0
    submitted = False
    while not submitted:
        if i >= len(questions):
            i = len(questions)  # fall through to review screen
        if i < len(questions):
            q = questions[i]
            render_question(console, q, i + 1, len(questions), flagged=i in flagged)
            if i in responses:
                console.print(f"[dim]Current answer: {', '.join(responses[i])}[/dim]")
            if show_timer:
                console.print(f"[dim]Time remaining {remaining()} · answered {len(responses)}/{len(questions)}[/dim]")
            raw = ask("Answer").strip().lower()
            if raw in {"q", "quit"}:
                confirm = ask("Abandon this exam? Nothing will be saved (y/N)").strip().lower()
                if confirm == "y":
                    return SessionOutcome(None, aborted=True, duration_s=int(time.monotonic() - started))
                continue
            if raw == "f":
                flagged.symmetric_difference_update({i})
                continue
            if raw == "s":
                i += 1
                continue
            if raw == "p":
                i = max(0, i - 1)
                continue
            if raw == "r":
                i = len(questions)
                continue
            selected = parse_response(raw, q)
            if selected is None:
                console.print(f"[yellow]Invalid response. {q.format_label}.[/yellow]")
                continue
            responses[i] = selected
            i += 1
            continue
        # Review screen
        table = Table(title="Review before submitting")
        table.add_column("#", justify="right")
        table.add_column("Answered")
        table.add_column("Flag")
        for n, _ in enumerate(questions):
            table.add_row(str(n + 1), ", ".join(responses.get(n, [])) or "[red]—[/red]", "⚑" if n in flagged else "")
        console.print(table)
        unanswered = len(questions) - len(responses)
        if unanswered:
            console.print(f"[yellow]{unanswered} unanswered question(s) will be scored as incorrect.[/yellow]")
        raw = ask("Enter a question number to revisit, or 'submit'").strip().lower()
        if raw == "submit":
            submitted = True
        elif raw.isdigit() and 1 <= int(raw) <= len(questions):
            i = int(raw) - 1
        elif raw in {"q", "quit"}:
            confirm = ask("Abandon this exam? Nothing will be saved (y/N)").strip().lower()
            if confirm == "y":
                return SessionOutcome(None, aborted=True, duration_s=int(time.monotonic() - started))

    duration = int(time.monotonic() - started)
    attempt_id = db.create_attempt(kind, scope_label)
    outcome = SessionOutcome(attempt_id, duration_s=duration)
    for n, q in enumerate(questions):
        selected = responses.get(n, [])
        ok = bool(selected) and q.check(selected)
        db.record_answer(attempt_id, q.id, q.domain, q.task, q.topic, selected, ok)
        outcome.results.append(Result(q, selected, ok))
    db.finish_attempt(attempt_id, outcome.total, outcome.correct, scaled_score(outcome.correct, outcome.total), duration)
    return outcome


def show_exam_report(console: Console, outcome: SessionOutcome, course: Course, ask: InputFn) -> None:
    scaled = scaled_score(outcome.correct, outcome.total)
    passed = scaled >= course.exam.get("passing_score", 720)
    verdict = "[bold green]PASS (estimated)[/bold green]" if passed else "[bold red]BELOW PASSING (estimated)[/bold red]"
    console.print(Panel(
        f"Raw score: {outcome.correct}/{outcome.total} ({100 * outcome.correct / max(outcome.total, 1):.1f}%)\n"
        f"Approximate scaled score: {scaled} / 1000 (passing 720) — {verdict}\n"
        f"Time used: {outcome.duration_s // 60} min {outcome.duration_s % 60} s\n"
        "[dim]Scaled score is a linear approximation; AWS does not publish its conversion.[/dim]",
        title="Exam result"))
    console.print(summary_table(outcome, course))
    topics = Counter(r.question.topic for r in outcome.results if not r.correct)
    if topics:
        console.print("[bold]Most-missed topics:[/bold] " + ", ".join(f"{t} ({n})" for t, n in topics.most_common(5)))
    choice = ask("Review explanations? [a]ll / [w]rong only / [n]o").strip().lower()
    if choice in {"a", "w"}:
        for n, r in enumerate(outcome.results, 1):
            if choice == "w" and r.correct:
                continue
            render_question(console, r.question, n, outcome.total)
            render_feedback(console, r.question, r.selected, r.correct)


def build_review_queue(db: Database, bank: list[Question], limit: int, rng: random.Random) -> list[Question]:
    """Questions whose most recent answer was wrong (spaced-repetition style)."""
    latest = db.latest_answer_by_question()
    by_id = {q.id: q for q in bank}
    wrong = [by_id[qid] for qid, row in latest.items() if not row["is_correct"] and qid in by_id]
    rng.shuffle(wrong)
    return wrong[:limit]
