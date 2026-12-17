"""Rich-based terminal helpers shared by the CLI."""

from __future__ import annotations

import os

from rich.console import Console
from rich.progress_bar import ProgressBar
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

_console: Console | None = None


def console() -> Console:
    global _console
    if _console is None:
        width = int(os.environ["COLUMNS"]) if os.environ.get("COLUMNS", "").isdigit() else None
        _console = Console(width=width, highlight=False)
    return _console


def ask(prompt: str, default: str | None = None) -> str:
    """Single choke point for user input so tests can drive the CLI via stdin."""
    result = Prompt.ask(prompt, default=default, console=console()) if default is not None else Prompt.ask(
        prompt, console=console()
    )
    return result or ""


def bar(pct: float, width: int = 24) -> ProgressBar:
    return ProgressBar(total=100, completed=max(0.0, min(100.0, pct)), width=width)


def pct_text(pct: float) -> Text:
    style = "green" if pct >= 75 else "yellow" if pct >= 40 else "red" if pct > 0 else "dim"
    return Text(f"{pct:5.1f}%", style=style)


def status_icon(status: str | None) -> str:
    return {
        "completed": "[green]✔[/green]",
        "validated": "[green]✔[/green]",
        "started": "[yellow]◐[/yellow]",
        "cleaned": "[yellow]◐[/yellow]",
        None: "[dim]○[/dim]",
    }.get(status, "[dim]○[/dim]")


def simple_table(title: str, columns: list[str]) -> Table:
    table = Table(title=title, title_justify="left", header_style="bold cyan")
    for column in columns:
        table.add_column(column)
    return table
