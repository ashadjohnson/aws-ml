"""Lesson parsing and rendering.

A lesson is a Markdown file whose second-level headings are the sixteen
standard sections (``## 1. Lesson overview`` ... ``## 16. Official documentation
and references``). The CLI pages through sections one at a time and remembers
the learner's position. Answers inside ``<details>`` blocks stay hidden until
the learner asks for them, so written exam questions are not spoiled.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from .curriculum import Lesson

REQUIRED_SECTIONS = [
    "Lesson overview",
    "Learning objectives",
    "Technical foundations",
    "Detailed explanations",
    "AWS service architecture",
    "Python implementation",
    "AWS CLI implementation",
    "Architecture diagram",
    "Practical engineering scenario",
    "Hands-on lab",
    "Common mistakes",
    "Troubleshooting",
    "Certification examination questions",
    "Knowledge assessment",
    "Key takeaways",
    "Official documentation and references",
]

SECTION_RE = re.compile(r"^##\s+(\d+)\.\s+(.+?)\s*$", re.MULTILINE)
DETAILS_RE = re.compile(r"<details>\s*(?:<summary>(.*?)</summary>)?(.*?)</details>", re.DOTALL | re.IGNORECASE)
LINK_RE = re.compile(r"https?://[^\s)>\]\"']+")


@dataclass
class Section:
    number: int
    title: str
    body: str


@dataclass
class ParsedLesson:
    title: str
    preamble: str
    sections: list[Section]

    def section(self, number: int) -> Section:
        for section in self.sections:
            if section.number == number:
                return section
        raise IndexError(number)

    @property
    def links(self) -> list[str]:
        text = self.preamble + "\n".join(s.body for s in self.sections)
        return sorted({link.rstrip(".,;") for link in LINK_RE.findall(text)})


def parse_lesson_text(text: str) -> ParsedLesson:
    title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else "Untitled lesson"
    matches = list(SECTION_RE.finditer(text))
    preamble = text[: matches[0].start()] if matches else text
    if title_match:
        preamble = preamble.replace(title_match.group(0), "", 1)
    sections = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append(Section(int(match.group(1)), match.group(2).strip(), text[match.end():end].strip()))
    return ParsedLesson(title, preamble.strip(), sections)


def parse_lesson(path: Path) -> ParsedLesson:
    return parse_lesson_text(path.read_text(encoding="utf-8"))


def structure_problems(parsed: ParsedLesson) -> list[str]:
    """Return a list of structural problems (empty when the lesson is well-formed)."""
    problems = []
    numbers = [s.number for s in parsed.sections]
    if numbers != list(range(1, len(REQUIRED_SECTIONS) + 1)):
        problems.append(f"sections numbered {numbers}, expected 1..{len(REQUIRED_SECTIONS)}")
    for expected, section in zip(REQUIRED_SECTIONS, parsed.sections):
        if not section.title.lower().startswith(expected.lower()):
            problems.append(f"section {section.number} titled {section.title!r}, expected {expected!r}")
        if len(section.body.split()) < 25:
            problems.append(f"section {section.number} ({section.title}) is too short")
    return problems


def hide_answers(markdown: str) -> str:
    def repl(match: re.Match) -> str:
        summary = (match.group(1) or "Answer").strip()
        return f"\n> 🔒 *{summary} hidden — press* **a** *to reveal answers in this section.*\n"

    return DETAILS_RE.sub(repl, markdown)


def reveal_answers(markdown: str) -> str:
    def repl(match: re.Match) -> str:
        summary = (match.group(1) or "Answer").strip()
        return f"\n**{summary}:**\n{match.group(2).strip()}\n"

    return DETAILS_RE.sub(repl, markdown)


def render_section(
    console: Console, lesson: Lesson, parsed: ParsedLesson, number: int, show_answers: bool = False
) -> None:
    section = parsed.section(number)
    body = reveal_answers(section.body) if show_answers else hide_answers(section.body)
    header = f"{lesson.id} · {lesson.title}"
    console.print()
    console.print(Panel(f"[bold]{section.number}. {section.title}[/bold]", subtitle=header, style="cyan"))
    console.print(Markdown(body, code_theme="monokai"))
    console.print(f"[dim]Section {section.number} of {len(parsed.sections)}[/dim]")


def render_full(console: Console, lesson: Lesson, parsed: ParsedLesson, show_answers: bool = False) -> None:
    console.print(Panel(f"[bold]{parsed.title}[/bold]", subtitle=f"{lesson.id} · ~{lesson.minutes} min"))
    if parsed.preamble:
        console.print(Markdown(parsed.preamble))
    for section in parsed.sections:
        body = reveal_answers(section.body) if show_answers else hide_answers(section.body)
        console.print(Markdown(f"## {section.number}. {section.title}\n\n{body}", code_theme="monokai"))


def has_hidden_answers(parsed: ParsedLesson, number: int) -> bool:
    return bool(DETAILS_RE.search(parsed.section(number).body))
