"""Command-line interface for the AWS Machine Learning Engineer Academy.

Run ``aws-ml-course`` with no arguments for the interactive dashboard, or use
any sub-command directly (``aws-ml-course --help`` lists them all).
"""

from __future__ import annotations

import json
import platform
import random
import sys
from dataclasses import dataclass
from typing import Optional

import typer
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from . import COURSE_VERSION, __version__
from . import assessments as qa
from . import claude as claude_mod
from . import labs as labs_mod
from .aws import COST_HINTS, caller_identity, confirm_action, credential_status, tool_available
from .configuration import (
    ContentNotFoundError,
    Settings,
    config_path,
    content_root,
    database_path,
    load_settings,
    set_setting,
)
from .curriculum import Course, Lesson, load_course
from .database import Database
from .lessons import has_hidden_answers, parse_lesson, render_full, render_section
from .progress import compute_readiness, overall_completion, weak_areas
from .terminal import ask, bar, console, pct_text, simple_table, status_icon

app = typer.Typer(
    name="aws-ml-course",
    help="AWS Machine Learning Engineer Academy — an interactive MLA-C02 / MLA-C01 course in your terminal.",
    no_args_is_help=False,
    add_completion=False,
    rich_markup_mode="rich",
)
claude_app = typer.Typer(help="Optional Claude helpers: explain lessons, review labs, generate questions.")
app.add_typer(claude_app, name="claude")


# --------------------------------------------------------------------------
# Shared context
# --------------------------------------------------------------------------

@dataclass
class Ctx:
    course: Course
    db: Database
    settings: Settings

    @property
    def lab_ids(self) -> list[str]:
        return [lab.id for lab in labs_mod.discover_labs()]


_ctx: Ctx | None = None


def ctx() -> Ctx:
    global _ctx
    if _ctx is None:
        try:
            course = load_course()
        except ContentNotFoundError as exc:
            console().print(f"[red]{exc}[/red]")
            raise typer.Exit(2)
        _ctx = Ctx(course, Database(), load_settings())
    return _ctx


def _reset_ctx() -> None:
    """Used by tests to force a fresh database/config per invocation."""
    global _ctx
    if _ctx is not None:
        _ctx.db.close()
    _ctx = None


def fail(message: str, code: int = 1) -> None:
    console().print(f"[red]{message}[/red]")
    raise typer.Exit(code)


# --------------------------------------------------------------------------
# Dashboard & interactive menu
# --------------------------------------------------------------------------

MENU = [
    ("1", "Continue Learning"),
    ("2", "Browse Course"),
    ("3", "Start a Hands-on Lab"),
    ("4", "Take a Knowledge Assessment"),
    ("5", "Certification Practice Exam"),
    ("6", "Review Weak Areas"),
    ("7", "View Progress"),
    ("8", "Course Resources"),
    ("0", "Exit"),
]


def render_dashboard() -> None:
    c = ctx()
    con = console()
    readiness = compute_readiness(c.course, c.db, c.lab_ids)
    completion = overall_completion(c.course, c.db, c.lab_ids)
    title = "AWS MACHINE LEARNING ENGINEER ACADEMY"
    con.print(f"\n[bold cyan]{title}[/bold cyan]\n[cyan]{'=' * len(title)}[/cyan]")
    cert = c.course.certification + (f" (covers all {c.course.also_covers} objectives)" if c.course.also_covers else "")
    con.print(f"Certification:    {cert}")
    con.print(f"Course Version:   {COURSE_VERSION}")
    con.print(f"Overall Progress: {completion:.0f}%\n")
    grid = Table.grid(padding=(0, 2))
    for _ in range(4):
        grid.add_column()
    for dp, domain in zip(readiness.domains, c.course.domains):
        grid.add_row(
            f"[bold]DOMAIN {domain.number}[/bold]",
            f"{domain.short_title:<28}",
            f"{domain.weight}%",
            f"{100 * dp.coverage:3.0f}% complete",
        )
    con.print(grid)
    done_lessons = len(c.db.completed_lessons() & {lesson.id for lesson in c.course.lessons})
    con.print(f"\nCompleted Lessons: {done_lessons}/{len(c.course.lessons)}")
    con.print(f"Completed Labs:    {len(c.db.validated_labs() & set(c.lab_ids))}/{len(c.lab_ids)}")
    readiness_text = readiness.status if readiness.status == "Not assessed" else f"{readiness.overall:.0f}% — {readiness.status}"
    con.print(f"Exam Readiness:    {readiness_text}")
    current = c.db.get_state("current_lesson")
    if current:
        con.print(f"[dim]Current lesson: {current}[/dim]")


def interactive_menu() -> None:
    con = console()
    while True:
        render_dashboard()
        con.print("\n[bold]What would you like to do?[/bold]")
        for key, label in MENU:
            con.print(f"  {key}. {label}")
        choice = ask("Select", default="1").strip().lower()
        if choice in {"0", "q", "quit", "exit"}:
            con.print("Progress saved. See you next time!")
            return
        try:
            if choice == "1":
                resume()
            elif choice == "2":
                syllabus(domain=None)
                lesson_id = ask("Open which lesson? (ID, or Enter to go back)", default="").strip()
                if lesson_id:
                    lesson(lesson_id=lesson_id)
            elif choice == "3":
                labs()
                lab_id = ask("Open which lab? (ID, or Enter to go back)", default="").strip()
                if lab_id:
                    lab(action=lab_id)
            elif choice == "4":
                scope = ask("Quiz scope (D1-D4, task like 2.3, lesson like D1-L03, or Enter for all)", default="").strip()
                quiz(scope=scope or None)
            elif choice == "5":
                full = ask("Full-length exam? (y/N)", default="n").strip().lower() == "y"
                exam(full=full)
            elif choice == "6":
                weak_areas_cmd()
                if ask("Start a review session of missed questions? (Y/n)", default="y").strip().lower() != "n":
                    review()
            elif choice == "7":
                progress()
            elif choice == "8":
                resources()
            else:
                con.print("[yellow]Please choose 0-8.[/yellow]")
        except typer.Exit:
            pass
        ask("Press Enter to return to the menu", default="")


@app.callback(invoke_without_command=True)
def main_callback(
    context: typer.Context,
    version: bool = typer.Option(False, "--version", help="Show version and exit."),
) -> None:
    if version:
        console().print(f"aws-ml-engineer-academy {__version__} (course {COURSE_VERSION})")
        raise typer.Exit()
    if context.invoked_subcommand is None:
        interactive_menu()


# --------------------------------------------------------------------------
# Course navigation
# --------------------------------------------------------------------------

@app.command()
def start() -> None:
    """Begin the course: overview, how it works, and your first lesson."""
    c = ctx()
    exam = c.course.exam
    con = console()
    con.print(Panel(
        f"[bold]{c.course.title}[/bold]\n"
        f"Target: {c.course.certification_name} ({c.course.certification}); also covers every {c.course.also_covers} objective.\n\n"
        f"Exam format: {exam.get('scored_questions')} scored + {exam.get('unscored_questions')} unscored questions, "
        f"pass mark {exam.get('passing_score')}/1000, types: {', '.join(exam.get('question_types', []))}.\n"
        f"Course: {len(c.course.lessons)} lessons · {len(c.lab_ids)} labs · {len(c.course.projects)} capstone projects · "
        f"~{c.course.total_minutes // 60} hours of lessons.\n\n"
        "How to study:\n"
        "  1. Read each lesson (`aws-ml-course next`), answer its written exam questions before revealing answers.\n"
        "  2. Do the lab (`aws-ml-course lab`) and validate it (`aws-ml-course lab validate`).\n"
        "  3. Quiz yourself per lesson/domain (`aws-ml-course quiz D1`), then `review` your misses.\n"
        "  4. Build the capstone projects, then sit `aws-ml-course exam --full` until readiness says Exam ready.\n\n"
        "[dim]AWS steps never run unless you pass --aws and confirm. Practice questions are unofficial.[/dim]",
        title="Welcome"))
    current = c.db.get_state("current_lesson")
    first = c.course.lesson(current) if current else c.course.lessons[0]
    if ask(f"Open {first.id} — {first.title} now? (Y/n)", default="y").strip().lower() != "n":
        open_lesson(first)


@app.command()
def syllabus(domain: Optional[str] = typer.Option(None, "--domain", "-d", help="Show one domain (D1-D4).")) -> None:
    """Show the full syllabus mapped to exam task statements, with your status."""
    c = ctx()
    status = c.db.lesson_status()
    validated = c.db.validated_labs()
    tree = Tree(f"[bold]{c.course.title}[/bold] — {c.course.certification} (also {c.course.also_covers})")
    for d in c.course.domains:
        if domain and d.id != c.course.domain(domain).id:
            continue
        dnode = tree.add(f"[bold cyan]Domain {d.number}: {d.title}[/bold cyan] ({d.weight}%)")
        for ts in d.task_statements:
            dnode.add(f"[dim]Task {ts.id}: {ts.title}[/dim]")
        for m in d.modules:
            mnode = dnode.add(f"[bold]{m.id}[/bold] {m.title}  [dim]tasks {', '.join(m.tasks)}[/dim]")
            for lesson_ in m.lessons:
                row = status.get(lesson_.id)
                icon = status_icon(row["status"] if row else None)
                tag = " [magenta](C02 new)[/magenta]" if lesson_.exam == "c02-new" else ""
                lab_tag = ""
                if lesson_.lab:
                    lab_tag = f"  [green]lab ✔[/green]" if lesson_.lab in validated else f"  [dim]lab {lesson_.lab}[/dim]"
                mnode.add(f"{icon} {lesson_.id} {lesson_.title}{tag} [dim]~{lesson_.minutes}m[/dim]{lab_tag}")
    console().print(tree)
    if not domain:
        pnode = Tree("[bold cyan]Capstone projects[/bold cyan]")
        for p in c.course.projects:
            pnode.add(f"{p.id} {p.title}  [dim]{', '.join(p.domains)}[/dim]")
        console().print(pnode)


@app.command()
def modules() -> None:
    """List modules with completion per module."""
    c = ctx()
    completed = c.db.completed_lessons()
    table = simple_table("Modules", ["Module", "Title", "Tasks", "Lessons", "Progress"])
    for m in c.course.modules:
        done = sum(1 for lesson_ in m.lessons if lesson_.id in completed)
        pct = 100 * done / len(m.lessons)
        table.add_row(m.id, m.title, ", ".join(m.tasks), f"{done}/{len(m.lessons)}", pct_text(pct))
    console().print(table)


def open_lesson(lesson_: Lesson, section: int | None = None, show_answers: bool = False, all_sections: bool = False) -> None:
    c = ctx()
    con = console()
    if not lesson_.path.exists():
        fail(f"Lesson file missing: {lesson_.path}")
    parsed = parse_lesson(lesson_.path)
    if all_sections:
        render_full(con, lesson_, parsed, show_answers)
        c.db.start_lesson(lesson_.id, len(parsed.sections))
        return
    row = c.db.lesson_status().get(lesson_.id)
    current = section or (row["last_section"] if row and row["last_section"] else 1)
    current = max(1, min(current, len(parsed.sections)))
    reveal = show_answers
    while True:
        c.db.start_lesson(lesson_.id, current)
        render_section(con, lesson_, parsed, current, show_answers=reveal)
        hints = "[n]ext  [p]rev  [g]oto N  [b]ookmark  [c]omplete  [q]uit"
        if has_hidden_answers(parsed, current) and not reveal:
            hints = "[a]nswers  " + hints
        choice = ask(hints, default="n").strip().lower()
        if choice in {"n", ""}:
            if current < len(parsed.sections):
                current += 1
                reveal = show_answers
                continue
            finish_lesson(lesson_)
            return
        if choice == "p":
            current = max(1, current - 1)
            reveal = show_answers
        elif choice == "a":
            reveal = True
        elif choice.startswith("g"):
            number = choice[1:].strip() or ask("Section number", default="1")
            if number.isdigit():
                current = max(1, min(int(number), len(parsed.sections)))
                reveal = show_answers
        elif choice == "b":
            note = ask("Bookmark note (optional)", default="")
            c.db.add_bookmark("lesson", lesson_.id, current, note)
            con.print(f"[green]Bookmarked {lesson_.id} section {current}.[/green]")
        elif choice == "c":
            finish_lesson(lesson_)
            return
        elif choice == "q":
            con.print(f"[dim]Saved your place: {lesson_.id} section {current}. Run `aws-ml-course resume` to continue.[/dim]")
            return


def finish_lesson(lesson_: Lesson) -> None:
    c = ctx()
    con = console()
    if ask(f"Mark {lesson_.id} as complete? (Y/n)", default="y").strip().lower() == "n":
        return
    c.db.complete_lesson(lesson_.id)
    con.print(f"[green]✔ {lesson_.id} completed.[/green]")
    nxt = c.course.next_lesson(lesson_.id)
    if nxt:
        c.db.set_state("current_lesson", nxt.id)
    suggestions = [f"aws-ml-course quiz {lesson_.id}"]
    if lesson_.lab:
        suggestions.insert(0, f"aws-ml-course lab {lesson_.lab}")
    if nxt:
        suggestions.append(f"aws-ml-course next   # {nxt.id} {nxt.title}")
    con.print("Suggested next steps:\n" + "\n".join(f"  • {s}" for s in suggestions))


@app.command()
def lesson(
    lesson_id: Optional[str] = typer.Argument(None, help="Lesson ID such as D1-L01. Defaults to your current lesson."),
    section: Optional[int] = typer.Option(None, "--section", "-s", help="Jump to a section (1-16)."),
    answers: bool = typer.Option(False, "--answers", help="Reveal hidden answers."),
    all_sections: bool = typer.Option(False, "--all", help="Print the whole lesson at once (no paging)."),
    complete: bool = typer.Option(False, "--complete", help="Mark the lesson complete without opening it."),
    incomplete: bool = typer.Option(False, "--incomplete", help="Mark the lesson as not complete."),
) -> None:
    """Read a lesson section by section (remembers your place)."""
    c = ctx()
    if lesson_id is None:
        lesson_id = c.db.get_state("current_lesson") or c.course.lessons[0].id
    try:
        lesson_ = c.course.lesson(lesson_id)
    except KeyError as exc:
        fail(str(exc.args[0]))
    if complete:
        c.db.complete_lesson(lesson_.id)
        console().print(f"[green]✔ {lesson_.id} marked complete.[/green]")
        return
    if incomplete:
        c.db.uncomplete_lesson(lesson_.id)
        console().print(f"{lesson_.id} marked as not complete.")
        return
    open_lesson(lesson_, section, answers, all_sections)


@app.command(name="next")
def next_lesson() -> None:
    """Open the next lesson you have not completed."""
    c = ctx()
    completed = c.db.completed_lessons()
    current = c.db.get_state("current_lesson")
    ordered = c.course.lessons
    start_index = c.course.lesson(current).index if current else 0
    candidates = ordered[start_index:] + ordered[:start_index]
    for lesson_ in candidates:
        if lesson_.id not in completed:
            open_lesson(lesson_)
            return
    console().print("[green]You have completed every lesson! Try `aws-ml-course exam --full`.[/green]")


@app.command()
def resume() -> None:
    """Resume exactly where you stopped (lesson section or in-progress lab)."""
    c = ctx()
    current = c.db.get_state("current_lesson")
    lab_id = c.db.get_state("current_lab")
    if lab_id and lab_id not in c.db.validated_labs():
        console().print(f"[yellow]Lab {lab_id} is in progress.[/yellow] Run `aws-ml-course lab validate {lab_id}` when done.")
    if not current:
        console().print("No saved position yet — starting the course.")
        open_lesson(c.course.lessons[0])
        return
    lesson_ = c.course.lesson(current)
    if lesson_.id in c.db.completed_lessons():
        nxt = c.course.next_lesson(lesson_.id)
        if nxt is None:
            console().print("[green]Course complete. Keep practising with `aws-ml-course exam --full`.[/green]")
            return
        lesson_ = nxt
    open_lesson(lesson_)


# --------------------------------------------------------------------------
# Labs & projects
# --------------------------------------------------------------------------

@app.command()
def labs() -> None:
    """List all hands-on labs and their status."""
    c = ctx()
    status = c.db.lab_status()
    table = simple_table("Hands-on labs", ["", "Lab ID", "Title", "Lesson", "Time", "AWS"])
    for lab_ in labs_mod.discover_labs():
        row = status.get(lab_.id)
        aws_flag = "[red]optional, billable[/red]" if lab_.billable else ("optional, free" if lab_.aws_steps else "local only")
        table.add_row(status_icon(row["status"] if row else None), lab_.id, lab_.title, lab_.lesson or "",
                      f"{lab_.estimated_minutes}m", aws_flag)
    console().print(table)
    console().print("[dim]Open a lab: aws-ml-course lab <ID> · run: lab run <ID> · validate: lab validate <ID>[/dim]")


@app.command()
def projects() -> None:
    """List the five capstone projects."""
    c = ctx()
    status = c.db.lab_status()
    table = simple_table("Capstone projects", ["", "ID", "Title", "Domains", "Time"])
    for p in labs_mod.discover_projects():
        row = status.get(p.id)
        table.add_row(status_icon(row["status"] if row else None), p.id, p.title, p.domain, f"{p.estimated_minutes}m")
    console().print(table)
    console().print("[dim]Open: aws-ml-course project P1 · run: project run P1 · validate: project validate P1[/dim]")


ACTIONS = {"info", "readme", "run", "validate", "cleanup", "list"}


def _resolve_exercise(identifier: str | None, kind: str) -> labs_mod.Exercise:
    c = ctx()
    if identifier:
        try:
            return labs_mod.find_exercise(identifier)
        except KeyError as exc:
            fail(str(exc.args[0]))
    if kind == "lab":
        current = c.db.get_state("current_lab")
        if current:
            return labs_mod.find_exercise(current)
        validated = c.db.validated_labs()
        current_lesson = c.db.get_state("current_lesson")
        all_labs = labs_mod.discover_labs()
        if current_lesson:
            lesson_ = c.course.lesson(current_lesson)
            for lab_ in all_labs:
                if lab_.lesson and c.course.lesson(lab_.lesson).index <= lesson_.index and lab_.id not in validated:
                    return lab_
        for lab_ in all_labs:
            if lab_.id not in validated:
                return lab_
        return all_labs[0]
    fail("Specify a project ID (P1-P5).")
    raise AssertionError


def show_exercise(ex: labs_mod.Exercise) -> None:
    con = console()
    lines = [f"[bold]{ex.id} — {ex.title}[/bold]", f"Domain {ex.domain} · ~{ex.estimated_minutes} min · {ex.directory}"]
    if ex.lesson:
        lines.append(f"Accompanies lesson {ex.lesson}")
    con.print(Panel("\n".join(lines), title=ex.kind.title()))
    sections = [
        ("Objectives", ex.objectives),
        ("Prerequisites", ex.prerequisites),
        ("Required packages", ex.packages),
        ("Required AWS permissions (optional AWS steps only)", ex.aws_permissions),
    ]
    for title, items in sections:
        if items:
            con.print(f"[bold]{title}[/bold]")
            for item in items:
                con.print(f"  • {item}")
    table = simple_table("Steps", ["#", "Step", "Command", "Where"])
    for n, step in enumerate(ex.steps, 1):
        where = "[red]AWS · billable[/red]" if step.billable else ("[yellow]AWS · free tier/no-cost[/yellow]" if step.aws else "local")
        table.add_row(str(n), step.name, step.run, where)
    con.print(table)
    if ex.expected_output:
        con.print(Panel(ex.expected_output, title="Expected output (local steps)", border_style="dim"))
    con.print(f"[dim]Full instructions: aws-ml-course {ex.kind} readme {ex.id}  ·  {ex.readme}[/dim]")


def run_exercise(ex: labs_mod.Exercise, use_aws: bool, only_step: int | None) -> bool:
    c = ctx()
    con = console()
    c.db.start_lab(ex.id)
    ok_all = True
    for n, step in enumerate(ex.steps, 1):
        if only_step and n != only_step:
            continue
        if step.aws and not use_aws:
            con.print(f"[dim]Skipping step {n} ({step.name}): AWS step — rerun with --aws to include it.[/dim]")
            continue
        if step.aws:
            resources = list(step.creates) or ["(read-only / no new resources)"]
            if step.billable or c.settings.confirm_billable:
                summary = f"Step {n}: {step.name} will call AWS in {c.settings.aws_region} " \
                          f"(profile: {c.settings.aws_profile or 'default chain'})."
                if step.billable:
                    summary += " It CREATES BILLABLE RESOURCES:"
                if not confirm_action(summary, resources, ask=lambda p: ask(p, default="no"), out=con.print):
                    con.print("[yellow]Skipped by user.[/yellow]")
                    continue
        con.rule(f"Step {n}: {step.name}")
        if step.description:
            con.print(f"[dim]{step.description}[/dim]")
        result = labs_mod.run_command(step.run, ex.directory, c.settings, aws=step.aws, echo=lambda line: con.print(line, markup=False, highlight=False))
        c.db.record_lab_run(ex.id, f"step:{n}", result.ok, result.output)
        if not result.ok:
            ok_all = False
            con.print(f"[red]Step {n} failed (exit {result.returncode}). See the Troubleshooting section of the README.[/red]")
            break
    if ok_all:
        con.print(f"[green]Steps finished. Next: aws-ml-course {ex.kind} validate {ex.id}[/green]")
    return ok_all


def validate_exercise(ex: labs_mod.Exercise) -> bool:
    c = ctx()
    con = console()
    if not ex.validate:
        fail(f"{ex.id} has no validation command.")
    con.rule(f"Validating {ex.id}")
    result = labs_mod.run_command(ex.validate, ex.directory, c.settings, echo=lambda line: con.print(line, markup=False, highlight=False))
    c.db.record_lab_run(ex.id, "validate", result.ok, result.output)
    if result.ok:
        c.db.validate_lab(ex.id, {"output_tail": result.output[-2000:]})
        con.print(f"[bold green]✔ {ex.id} validated and recorded.[/bold green]")
    else:
        c.db.start_lab(ex.id)
        con.print(f"[bold red]✘ Validation failed for {ex.id}.[/bold red] Fix the issues above and run validate again.")
    return result.ok


def cleanup_exercise(ex: labs_mod.Exercise, use_aws: bool) -> None:
    c = ctx()
    con = console()
    if ex.cleanup_local:
        con.rule(f"Local cleanup for {ex.id}")
        result = labs_mod.run_command(ex.cleanup_local, ex.directory, c.settings, echo=lambda line: con.print(line, markup=False, highlight=False))
        c.db.record_lab_run(ex.id, "cleanup:local", result.ok, result.output)
    if use_aws:
        if not ex.cleanup_aws:
            con.print("This lab creates no AWS resources; nothing to delete.")
        else:
            summary = (f"AWS cleanup for {ex.id} will DELETE resources tagged Project=mla-academy with prefix "
                       f"'{c.settings.resource_prefix}' in {c.settings.aws_region}. The script lists each resource first.")
            if confirm_action(summary, [ex.cleanup_aws], ask=lambda p: ask(p, default="no"), phrase="delete", out=con.print):
                result = labs_mod.run_command(ex.cleanup_aws, ex.directory, c.settings, aws=True,
                                              echo=lambda line: con.print(line, markup=False, highlight=False))
                c.db.record_lab_run(ex.id, "cleanup:aws", result.ok, result.output)
            else:
                con.print("[yellow]AWS cleanup cancelled — nothing was deleted.[/yellow]")
    elif ex.cleanup_aws:
        con.print(f"[dim]If you ran AWS steps, also run: aws-ml-course {ex.kind} cleanup {ex.id} --aws[/dim]")
    c.db.mark_lab_cleaned(ex.id)


def handle_exercise(kind: str, action: str | None, identifier: str | None, use_aws: bool, step: int | None) -> None:
    con = console()
    if action and action.lower() not in ACTIONS:
        identifier, action = action, "info"
    action = (action or "info").lower()
    if action == "list":
        labs() if kind == "lab" else projects()
        return
    ex = _resolve_exercise(identifier, kind)
    if action == "info":
        show_exercise(ex)
        ctx().db.start_lab(ex.id)
        if sys.stdin.isatty() and ask("Run the local steps now? (y/N)", default="n").strip().lower() == "y":
            run_exercise(ex, use_aws, step)
    elif action == "readme":
        con.print(Markdown(ex.readme.read_text(encoding="utf-8"), code_theme="monokai"))
    elif action == "run":
        if not run_exercise(ex, use_aws, step):
            raise typer.Exit(1)
    elif action == "validate":
        if not validate_exercise(ex):
            raise typer.Exit(1)
    elif action == "cleanup":
        cleanup_exercise(ex, use_aws)


@app.command()
def lab(
    action: Optional[str] = typer.Argument(None, help="Lab ID, or an action: info | readme | run | validate | cleanup | list"),
    lab_id: Optional[str] = typer.Argument(None, help="Lab ID when an action is given (defaults to your current lab)."),
    use_aws: bool = typer.Option(False, "--aws", help="Include steps that call AWS (each one asks for confirmation)."),
    step: Optional[int] = typer.Option(None, "--step", help="Run only this step number."),
) -> None:
    """Open, run, validate, or clean up a hands-on lab."""
    handle_exercise("lab", action, lab_id, use_aws, step)


@app.command()
def project(
    action: Optional[str] = typer.Argument(None, help="Project ID (P1-P5), or info | readme | run | validate | cleanup | list"),
    project_id: Optional[str] = typer.Argument(None, help="Project ID when an action is given."),
    use_aws: bool = typer.Option(False, "--aws", help="Include steps that call AWS (each one asks for confirmation)."),
    step: Optional[int] = typer.Option(None, "--step", help="Run only this step number."),
) -> None:
    """Open, run, validate, or clean up a capstone project."""
    if action is None and project_id is None:
        projects()
        return
    handle_exercise("project", action, project_id, use_aws, step)


# --------------------------------------------------------------------------
# Assessments
# --------------------------------------------------------------------------

def _bank() -> list[qa.Question]:
    try:
        return qa.load_bank()
    except qa.QuestionBankError as exc:
        fail(f"Question bank error: {exc}")
        raise


@app.command()
def quiz(
    scope: Optional[str] = typer.Argument(None, help="D1-D4, a task (2.3), a lesson (D1-L03), or a topic slug."),
    count: Optional[int] = typer.Option(None, "--count", "-n", help="Number of questions."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Random seed (repeatable quizzes)."),
) -> None:
    """Knowledge assessment with feedback after every answer."""
    c = ctx()
    try:
        resolved = qa.resolve_scope(scope, c.course)
    except KeyError as exc:
        fail(str(exc.args[0]))
    rng = random.Random(seed)
    bank = _bank()
    questions = qa.select_questions(bank, count or c.settings.quiz_questions, rng, resolved, history=qa.history_map(c.db))
    if not questions:
        fail(f"No questions match {resolved.label!r}.")
    outcome = qa.run_quiz(console(), c.db, questions, "quiz", resolved.label, ask)
    if outcome.total:
        pct = 100 * outcome.correct / outcome.total
        console().print(Panel(f"Score: {outcome.correct}/{outcome.total} ({pct:.0f}%)", title="Quiz complete"))
        console().print(qa.summary_table(outcome, c.course))
        if outcome.correct < outcome.total:
            console().print("[dim]Missed questions join your review queue: aws-ml-course review[/dim]")


@app.command()
def exam(
    full: bool = typer.Option(False, "--full", help="Full-length, exam-weighted practice exam."),
    domain: Optional[str] = typer.Option(None, "--domain", "-d", help="Domain exam (D1-D4)."),
    count: Optional[int] = typer.Option(None, "--count", "-n", help="Override the number of questions."),
    minutes: Optional[int] = typer.Option(None, "--minutes", help="Override the time limit."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Random seed."),
) -> None:
    """Certification practice exam (answers revealed only after you submit)."""
    c = ctx()
    rng = random.Random(seed)
    bank = _bank()
    history = qa.history_map(c.db)
    weights = {d.id: float(d.weight) for d in c.course.domains}
    if domain:
        d = c.course.domain(domain)
        blueprint = qa.load_blueprint("domain", d.id)
        n = count or int(blueprint["questions"])
        mins = minutes or int(blueprint["minutes"])
        scope = qa.Scope(f"Domain {d.number} exam: {d.title}", lambda q, did=d.id: q.domain == did)
        task_weights = blueprint.get("task_weights")
        if task_weights:
            alloc = qa.allocate_by_weight(n, {str(k): float(v) for k, v in task_weights.items()})
            questions = []
            for task_id, k in alloc.items():
                pool = [q for q in bank if q.task == task_id and q.domain == d.id]
                questions += qa.weighted_sample(pool, k, rng, history)
            if len(questions) < n:
                rest = [q for q in bank if q.domain == d.id and q not in questions]
                questions += qa.weighted_sample(rest, n - len(questions), rng, history)
            rng.shuffle(questions)
        else:
            questions = qa.select_questions(bank, n, rng, scope, history=history)
        kind, label = "exam", scope.label
    elif full:
        blueprint = qa.load_blueprint("full", "blueprint")
        n = count or c.settings.full_exam_questions or int(blueprint["questions"])
        mins = minutes or c.settings.full_exam_minutes or int(blueprint["minutes"])
        questions = qa.select_questions(bank, n, rng, domain_weights=weights, history=history)
        kind, label = "full-exam", f"Full practice exam ({c.course.certification})"
    else:
        n = count or c.settings.exam_questions
        mins = minutes or max(10, round(n * c.course.exam.get("duration_minutes", 130) / c.course.exam.get("total_questions", 65)))
        questions = qa.select_questions(bank, n, rng, domain_weights=weights, history=history)
        kind, label = "exam", f"Mini practice exam ({n} questions)"
    if len(questions) < n:
        console().print(f"[yellow]Only {len(questions)} questions available for this exam.[/yellow]")
    outcome = qa.run_exam(console(), c.db, questions, kind, label, ask, mins, c.settings.show_timer)
    if outcome.aborted:
        console().print("Exam abandoned; nothing recorded.")
        return
    qa.show_exam_report(console(), outcome, c.course, ask)


@app.command()
def review(
    count: int = typer.Option(10, "--count", "-n", help="Maximum questions to review."),
    seed: Optional[int] = typer.Option(None, "--seed"),
) -> None:
    """Re-attempt questions you most recently answered incorrectly."""
    c = ctx()
    rng = random.Random(seed)
    queue = qa.build_review_queue(c.db, _bank(), count, rng)
    if not queue:
        console().print("[green]Your review queue is empty — no outstanding missed questions.[/green]")
        areas = weak_areas(c.course, c.db)
        if areas:
            console().print(f"Weakest area: {areas[0].kind} {areas[0].key}. Try `aws-ml-course quiz {areas[0].key}`.")
        return
    outcome = qa.run_quiz(console(), c.db, queue, "review", f"Review of {len(queue)} missed question(s)", ask)
    if outcome.total:
        console().print(f"Review result: {outcome.correct}/{outcome.total} now correct. "
                        "Correctly answered questions leave the review queue.")


# --------------------------------------------------------------------------
# Progress
# --------------------------------------------------------------------------

@app.command()
def progress(explain: bool = typer.Option(False, "--explain", help="Explain how exam readiness is calculated.")) -> None:
    """Progress dashboard with per-domain readiness."""
    c = ctx()
    con = console()
    render_dashboard()
    readiness = compute_readiness(c.course, c.db, c.lab_ids)
    table = simple_table("Domain readiness", ["Domain", "Weight", "Lessons", "Labs", "Answered", "Accuracy", "Readiness", ""])
    for dp in readiness.domains:
        table.add_row(dp.domain_id + " " + dp.title[:34], f"{dp.weight}%", f"{dp.lessons_done}/{dp.lessons_total}",
                      f"{dp.labs_done}/{dp.labs_total}", str(dp.answered),
                      f"{100 * dp.accuracy:.0f}%" if dp.answered else "—", pct_text(dp.readiness), bar(dp.readiness))
    con.print(table)
    con.print(f"Overall readiness: [bold]{readiness.overall:.1f}%[/bold] — {readiness.status} "
              f"({readiness.answered} answers recorded)")
    attempts = [a for a in c.db.attempts(100) if a.kind == "full-exam"]
    if attempts:
        best = max(attempts, key=lambda a: a.scaled_score or 0)
        con.print(f"Full exams taken: {len(attempts)} · latest {attempts[0].scaled_score} · best {best.scaled_score} (pass 720)")
    if explain:
        from . import progress as progress_mod

        con.print(Panel(Markdown(progress_mod.__doc__ or ""), title="How readiness is calculated"))
        for dp in readiness.domains:
            con.print(f"  {dp.domain_id}: 100 × (0.75 × {dp.accuracy:.2f} × {dp.confidence:.2f} + 0.25 × {dp.coverage:.2f})"
                      f" = {dp.readiness:.1f}  (weight {dp.weight}%)")
    else:
        con.print("[dim]Run `aws-ml-course progress --explain` to see the readiness formula.[/dim]")


@app.command()
def history(limit: int = typer.Option(25, "--limit", "-n")) -> None:
    """Quiz and exam history."""
    c = ctx()
    attempts = c.db.attempts(limit)
    if not attempts:
        console().print("No assessments yet. Try `aws-ml-course quiz`.")
        return
    table = simple_table("Assessment history", ["#", "When (UTC)", "Type", "Scope", "Score", "Scaled", "Time"])
    for a in attempts:
        table.add_row(str(a.id), (a.finished_at or "")[:16].replace("T", " "), a.kind, a.scope[:46],
                      f"{a.correct}/{a.total} ({a.score_pct:.0f}%)", str(a.scaled_score or "—"),
                      f"{(a.duration_s or 0) // 60}m")
    console().print(table)


@app.command(name="weak-areas")
def weak_areas_cmd(limit: int = typer.Option(10, "--limit", "-n")) -> None:
    """Topics and task statements where you need more practice, with what to study."""
    c = ctx()
    areas = weak_areas(c.course, c.db, limit=limit)
    if not areas:
        answered = len(c.db.answers())
        msg = "No weak areas detected (accuracy ≥ 70% everywhere you have 2+ answers)." if answered else \
            "No answers yet — take `aws-ml-course quiz` to discover weak areas."
        console().print(f"[green]{msg}[/green]")
        return
    table = simple_table("Weak areas (worst first)", ["Kind", "Area", "Answered", "Accuracy", "Study", "Practise"])
    for a in areas:
        label = a.key
        if a.kind == "task":
            label = f"{a.key} {c.course.task_statement(a.key).title[:40]}"
        table.add_row(a.kind, label, str(a.answered), f"{100 * a.accuracy:.0f}%",
                      ", ".join(a.lessons[:3]) or "—", f"aws-ml-course quiz {a.key}")
    console().print(table)
    console().print("[dim]Review missed questions with `aws-ml-course review`.[/dim]")


@app.command()
def bookmarks(
    action: str = typer.Argument("list", help="list | add | remove"),
    ref: Optional[str] = typer.Argument(None, help="Lesson/lab/question ID to add, or bookmark number to remove."),
    note: str = typer.Option("", "--note"),
    section: Optional[int] = typer.Option(None, "--section", "-s"),
) -> None:
    """Manage bookmarks (lessons, labs, questions)."""
    c = ctx()
    if action == "add":
        if not ref:
            fail("Give an ID to bookmark.")
        kind = "lab" if ref.upper().endswith("-LAB") else "project" if ref.upper().startswith("P") else \
            "lesson" if "-L" in ref.upper() else "question"
        c.db.add_bookmark(kind, ref.upper(), section, note)
        console().print(f"[green]Bookmarked {ref.upper()}.[/green]")
        return
    if action == "remove":
        if not ref or not ref.isdigit():
            fail("Give the bookmark number shown by `bookmarks list`.")
        console().print("Removed." if c.db.remove_bookmark(int(ref)) else "No such bookmark.")
        return
    rows = c.db.bookmarks()
    if not rows:
        console().print("No bookmarks. Press [b] while reading a lesson, or `aws-ml-course bookmarks add D1-L03`.")
        return
    table = simple_table("Bookmarks", ["#", "Kind", "Ref", "Section", "Note", "Created"])
    for r in rows:
        table.add_row(str(r["id"]), r["kind"], r["ref"], str(r["section"] or ""), r["note"] or "", r["created_at"][:10])
    console().print(table)


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------

@app.command()
def doctor(check_aws: bool = typer.Option(False, "--aws", help="Also call sts:GetCallerIdentity (free, read-only).")) -> None:
    """Check your environment: Python, packages, content, database, AWS, Terraform, Claude."""
    import importlib.util

    con = console()
    table = simple_table("Environment check", ["Check", "Status", "Detail"])
    ok = "[green]OK[/green]"
    warn = "[yellow]WARN[/yellow]"
    bad = "[red]FAIL[/red]"
    py_ok = sys.version_info >= (3, 12)
    table.add_row("Python ≥ 3.12", ok if py_ok else bad, platform.python_version())
    for module, required in [("typer", True), ("rich", True), ("yaml", True), ("boto3", True), ("numpy", True),
                             ("pandas", True), ("sklearn", True), ("pyarrow", True), ("xgboost", False), ("sagemaker", False)]:
        found = importlib.util.find_spec(module) is not None
        status = ok if found else (bad if required else warn)
        detail = "installed" if found else ("missing — run `uv sync`" if required else escape(f"optional — `uv pip install -e '.[{module}]'`"))
        table.add_row(f"package {module}", status, detail)
    try:
        root = content_root()
        course = load_course()
        table.add_row("Course content", ok, f"{root} ({len(course.lessons)} lessons)")
        missing = [lesson_.id for lesson_ in course.lessons if not lesson_.path.exists()]
        table.add_row("Lesson files", ok if not missing else bad, "all present" if not missing else f"missing {missing}")
        try:
            bank = qa.load_bank()
            table.add_row("Question bank", ok, f"{len(bank)} questions")
        except qa.QuestionBankError as exc:
            table.add_row("Question bank", bad, str(exc))
        table.add_row("Labs", ok, f"{len(labs_mod.discover_labs())} labs, {len(labs_mod.discover_projects())} projects")
    except ContentNotFoundError as exc:
        table.add_row("Course content", bad, str(exc))
    try:
        db = Database()
        db.get_state("x")
        table.add_row("Progress database", ok, str(database_path()))
        db.close()
    except Exception as exc:  # pragma: no cover - environment specific
        table.add_row("Progress database", bad, str(exc))
    settings = load_settings()
    creds = credential_status(settings.aws_profile, settings.aws_region)
    table.add_row("AWS credentials", ok if creds.available else warn,
                  f"{creds.message} (method: {creds.method}, profile: {settings.aws_profile or 'default'}, region: {settings.aws_region})"
                  if creds.available else f"{creds.message} — only needed for optional AWS steps")
    if check_aws and creds.available:
        try:
            ident = caller_identity(settings.aws_profile, settings.aws_region)
            table.add_row("AWS identity", ok, f"account {ident['Account']} · {ident['Arn']}")
        except Exception as exc:
            table.add_row("AWS identity", bad, str(exc)[:200])
    for tool, why in [("aws", "AWS CLI exercises"), ("terraform", "Terraform labs/projects"),
                      ("uv", "environment management"), ("claude", "optional Claude helpers"), ("docker", "optional container labs")]:
        path = tool_available(tool)
        table.add_row(f"{tool} CLI", ok if path else warn, path or f"not found — needed only for {why}")
    con.print(table)


@app.command()
def config(
    action: str = typer.Argument("show", help="show | get | set | path"),
    key: Optional[str] = typer.Argument(None),
    value: Optional[str] = typer.Argument(None),
) -> None:
    """View or change settings (stored in YAML; never stores credentials)."""
    con = console()
    if action == "path":
        con.print(str(config_path()))
        return
    if action == "set":
        if key is None or value is None:
            fail("Usage: aws-ml-course config set <key> <value>")
        try:
            set_setting(key, value)
        except (KeyError, ValueError) as exc:
            fail(str(exc))
        con.print(f"[green]{key} = {value}[/green]")
        return
    settings = load_settings()
    if action == "get":
        if key is None or key not in Settings.editable_keys():
            fail(f"Valid keys: {', '.join(sorted(Settings.editable_keys()))}")
        con.print(str(getattr(settings, key)))
        return
    table = simple_table(f"Settings ({config_path()})", ["Key", "Value"])
    for k in sorted(Settings.editable_keys()):
        table.add_row(k, str(getattr(settings, k)) or "[dim](default chain)[/dim]")
    con.print(table)
    con.print(f"[dim]Progress database: {database_path()}[/dim]")


@app.command()
def resources(domain: Optional[str] = typer.Option(None, "--domain", "-d")) -> None:
    """Official exam guide, AWS documentation, workshops and course docs."""
    import yaml

    c = ctx()
    data = yaml.safe_load((content_root() / "curriculum" / "resources.yaml").read_text())
    con = console()
    exam_ = c.course.exam
    con.print(Panel(
        f"Exam guide ({c.course.certification}): {exam_.get('guide_url')}\n"
        f"C01 → C02 comparison: {exam_.get('comparison_url')}\n"
        f"Certification page: {exam_.get('overview_url')}", title="Official exam resources"))
    for group in data["groups"]:
        if domain and group.get("domain") not in (None, c.course.domain(domain).id):
            continue
        table = simple_table(group["title"], ["Resource", "Why use it", "URL"])
        for item in group["items"]:
            table.add_row(item["name"], item["why"], item["url"])
        con.print(table)
    con.print(f"[dim]Course docs: {content_root() / 'docs'}[/dim]")
    for key, hint in COST_HINTS.items():
        if key in {"sagemaker-endpoint-ml.m5.large", "nat-gateway"}:
            con.print(f"[yellow]Cost reminder:[/yellow] {hint}")


@app.command()
def reset(yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt.")) -> None:
    """Erase all progress (lessons, labs, attempts, bookmarks)."""
    c = ctx()
    if not yes and ask("Type 'reset' to erase all progress", default="").strip() != "reset":
        console().print("Cancelled.")
        return
    c.db.reset()
    console().print("[green]Progress reset.[/green]")


@app.command()
def datasets(
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Directory (default: datasets/generated)."),
) -> None:
    """Generate the synthetic datasets used across labs and projects."""
    from .datasets import write_all

    target = write_all(output)
    console().print(f"[green]Datasets written to {target}[/green]")


# --------------------------------------------------------------------------
# Claude integration (optional)
# --------------------------------------------------------------------------

def _deliver(name: str, prompt: str, print_only: bool, cwd=None) -> str | None:
    con = console()
    settings = load_settings()
    if print_only or not settings.claude_enabled or not claude_mod.claude_cli():
        path = claude_mod.save_prompt(name, prompt)
        reason = "--print-only" if print_only else ("claude_enabled is false" if not settings.claude_enabled else "`claude` CLI not found")
        con.print(f"[yellow]{reason}:[/yellow] prompt saved to {path}\nPaste it into Claude (or run `claude -p < {path}`).")
        return None
    con.print("[dim]Asking Claude (claude -p)…[/dim]")
    try:
        reply = claude_mod.run_claude(prompt, cwd=cwd)
    except Exception as exc:
        path = claude_mod.save_prompt(name, prompt)
        con.print(f"[red]Claude call failed: {exc}[/red]\nPrompt saved to {path}.")
        return None
    return reply


@claude_app.command("explain")
def claude_explain(
    lesson_id: str = typer.Argument(..., help="Lesson ID, e.g. D2-L05"),
    section: Optional[int] = typer.Option(None, "--section", "-s"),
    level: str = typer.Option("intermediate", "--level", help="beginner | intermediate | advanced"),
    question: str = typer.Option("", "--question", "-q", help="Your specific question."),
    print_only: bool = typer.Option(False, "--print-only", help="Only write the prompt to a file."),
) -> None:
    """Ask Claude to explain a lesson or section."""
    c = ctx()
    lesson_ = c.course.lesson(lesson_id)
    prompt = claude_mod.explain_prompt(lesson_, parse_lesson(lesson_.path), section, level, question)
    reply = _deliver(f"explain-{lesson_.id}", prompt, print_only)
    if reply:
        console().print(Markdown(reply))


@claude_app.command("review")
def claude_review(
    lab_id: str = typer.Argument(..., help="Lab or project ID"),
    print_only: bool = typer.Option(False, "--print-only"),
) -> None:
    """Ask Claude to review your lab implementation."""
    c = ctx()
    ex = labs_mod.find_exercise(lab_id)
    row = c.db.conn.execute(
        "SELECT output FROM lab_runs WHERE lab_id = ? AND action = 'validate' ORDER BY id DESC LIMIT 1", (ex.id,)
    ).fetchone()
    prompt = claude_mod.review_prompt(ex, row["output"][-4000:] if row else "")
    reply = _deliver(f"review-{ex.id}", prompt, print_only, cwd=ex.directory)
    if reply:
        console().print(Markdown(reply))


@claude_app.command("questions")
def claude_questions(
    scope: str = typer.Argument(..., help="D1-D4, a task like 2.3, a lesson ID, or a topic"),
    count: int = typer.Option(5, "--count", "-n"),
    print_only: bool = typer.Option(False, "--print-only"),
) -> None:
    """Generate extra unofficial practice questions (validated before saving)."""
    c = ctx()
    resolved = qa.resolve_scope(scope, c.course)
    bank = _bank()
    existing = [q for q in bank if resolved.predicate(q)]
    prompt = claude_mod.questions_prompt(c.course, resolved.label, scope, count, existing)
    reply = _deliver(f"questions-{scope}", prompt, print_only)
    if not reply:
        return
    domain_hint = existing[0].domain if existing else None
    accepted = claude_mod.parse_generated_questions(reply, {q.id for q in bank}, domain_hint)
    if not accepted:
        fail("Claude's reply contained no valid questions; nothing saved.")
    path = claude_mod.save_generated(accepted)
    console().print(f"[green]Saved {len(accepted)} validated question(s) to {path}.[/green] "
                    "They are marked generated-unofficial and appear in quizzes immediately.")


def main() -> None:  # entry point for `aws-ml-course`
    try:
        app()
    except KeyboardInterrupt:
        console().print("\nInterrupted — progress saved.")
        sys.exit(130)


if __name__ == "__main__":
    main()
