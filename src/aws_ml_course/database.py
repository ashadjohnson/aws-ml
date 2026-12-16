"""SQLite persistence for learner progress.

All state lives in a single file (see ``configuration.database_path``). The
schema is versioned with ``PRAGMA user_version`` so future releases can migrate
an existing learner's database in place instead of wiping progress.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .configuration import database_path

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS lesson_progress (
    lesson_id      TEXT PRIMARY KEY,
    status         TEXT NOT NULL CHECK (status IN ('started', 'completed')),
    last_section   INTEGER NOT NULL DEFAULT 0,
    started_at     TEXT NOT NULL,
    completed_at   TEXT
);

CREATE TABLE IF NOT EXISTS lab_progress (
    lab_id         TEXT PRIMARY KEY,
    status         TEXT NOT NULL CHECK (status IN ('started', 'validated', 'cleaned')),
    started_at     TEXT NOT NULL,
    validated_at   TEXT,
    details        TEXT
);

CREATE TABLE IF NOT EXISTS lab_runs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    lab_id         TEXT NOT NULL,
    action         TEXT NOT NULL,
    succeeded      INTEGER NOT NULL CHECK (succeeded IN (0, 1)),
    output         TEXT,
    ran_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_lab_runs_lab ON lab_runs (lab_id);

CREATE TABLE IF NOT EXISTS attempts (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    kind           TEXT NOT NULL CHECK (kind IN ('quiz', 'exam', 'full-exam', 'review')),
    scope          TEXT NOT NULL,
    started_at     TEXT NOT NULL,
    finished_at    TEXT,
    total          INTEGER NOT NULL DEFAULT 0,
    correct        INTEGER NOT NULL DEFAULT 0,
    score_pct      REAL,
    scaled_score   INTEGER,
    duration_s     INTEGER
);

CREATE TABLE IF NOT EXISTS answers (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    attempt_id     INTEGER NOT NULL REFERENCES attempts (id) ON DELETE CASCADE,
    question_id    TEXT NOT NULL,
    domain_id      TEXT NOT NULL,
    task_id        TEXT NOT NULL,
    topic          TEXT NOT NULL,
    selected       TEXT NOT NULL,      -- JSON list of option keys
    is_correct     INTEGER NOT NULL CHECK (is_correct IN (0, 1)),
    answered_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_answers_question ON answers (question_id);
CREATE INDEX IF NOT EXISTS ix_answers_topic ON answers (topic);
CREATE INDEX IF NOT EXISTS ix_answers_domain ON answers (domain_id);

CREATE TABLE IF NOT EXISTS bookmarks (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    kind           TEXT NOT NULL CHECK (kind IN ('lesson', 'lab', 'question', 'project')),
    ref            TEXT NOT NULL,
    section        INTEGER,
    note           TEXT,
    created_at     TEXT NOT NULL,
    UNIQUE (kind, ref, section)
);

CREATE TABLE IF NOT EXISTS state (
    key            TEXT PRIMARY KEY,
    value          TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class Attempt:
    id: int
    kind: str
    scope: str
    started_at: str
    finished_at: str | None
    total: int
    correct: int
    score_pct: float | None
    scaled_score: int | None
    duration_s: int | None


class Database:
    """Thin repository over SQLite. One instance per CLI invocation."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else database_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._migrate()

    def _migrate(self) -> None:
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if version < 1:
            self.conn.executescript(SCHEMA)
            self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    # ---- key/value state ---------------------------------------------
    def get_state(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_state(self, key: str, value: str) -> None:
        with self.transaction() as c:
            c.execute(
                "INSERT INTO state (key, value) VALUES (?, ?) "
                "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # ---- lessons -----------------------------------------------------
    def start_lesson(self, lesson_id: str, section: int = 0) -> None:
        with self.transaction() as c:
            c.execute(
                "INSERT INTO lesson_progress (lesson_id, status, last_section, started_at) "
                "VALUES (?, 'started', ?, ?) "
                "ON CONFLICT (lesson_id) DO UPDATE SET last_section = excluded.last_section",
                (lesson_id, section, now()),
            )
            c.execute(
                "INSERT INTO state (key, value) VALUES ('current_lesson', ?) "
                "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (lesson_id,),
            )

    def set_lesson_section(self, lesson_id: str, section: int) -> None:
        self.start_lesson(lesson_id, section)

    def complete_lesson(self, lesson_id: str) -> None:
        with self.transaction() as c:
            c.execute(
                "INSERT INTO lesson_progress (lesson_id, status, last_section, started_at, completed_at) "
                "VALUES (?, 'completed', 0, ?, ?) "
                "ON CONFLICT (lesson_id) DO UPDATE SET status = 'completed', completed_at = excluded.completed_at",
                (lesson_id, now(), now()),
            )

    def uncomplete_lesson(self, lesson_id: str) -> None:
        with self.transaction() as c:
            c.execute(
                "UPDATE lesson_progress SET status = 'started', completed_at = NULL WHERE lesson_id = ?",
                (lesson_id,),
            )

    def lesson_status(self) -> dict[str, sqlite3.Row]:
        rows = self.conn.execute("SELECT * FROM lesson_progress").fetchall()
        return {row["lesson_id"]: row for row in rows}

    def completed_lessons(self) -> set[str]:
        rows = self.conn.execute("SELECT lesson_id FROM lesson_progress WHERE status = 'completed'")
        return {row["lesson_id"] for row in rows}

    # ---- labs --------------------------------------------------------
    def start_lab(self, lab_id: str) -> None:
        with self.transaction() as c:
            c.execute(
                "INSERT INTO lab_progress (lab_id, status, started_at) VALUES (?, 'started', ?) "
                "ON CONFLICT (lab_id) DO NOTHING",
                (lab_id, now()),
            )
            c.execute(
                "INSERT INTO state (key, value) VALUES ('current_lab', ?) "
                "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (lab_id,),
            )

    def validate_lab(self, lab_id: str, details: dict[str, Any]) -> None:
        with self.transaction() as c:
            c.execute(
                "INSERT INTO lab_progress (lab_id, status, started_at, validated_at, details) "
                "VALUES (?, 'validated', ?, ?, ?) "
                "ON CONFLICT (lab_id) DO UPDATE SET status = 'validated', "
                "validated_at = excluded.validated_at, details = excluded.details",
                (lab_id, now(), now(), json.dumps(details)),
            )

    def mark_lab_cleaned(self, lab_id: str) -> None:
        with self.transaction() as c:
            # Cleaning up never removes credit for a validated lab.
            c.execute(
                "UPDATE lab_progress SET status = 'cleaned' WHERE lab_id = ? AND status = 'started'",
                (lab_id,),
            )

    def record_lab_run(self, lab_id: str, action: str, succeeded: bool, output: str = "") -> None:
        with self.transaction() as c:
            c.execute(
                "INSERT INTO lab_runs (lab_id, action, succeeded, output, ran_at) VALUES (?, ?, ?, ?, ?)",
                (lab_id, action, int(succeeded), output[-20000:], now()),
            )

    def lab_status(self) -> dict[str, sqlite3.Row]:
        rows = self.conn.execute("SELECT * FROM lab_progress").fetchall()
        return {row["lab_id"]: row for row in rows}

    def validated_labs(self) -> set[str]:
        rows = self.conn.execute(
            "SELECT lab_id FROM lab_progress WHERE validated_at IS NOT NULL"
        ).fetchall()
        return {row["lab_id"] for row in rows}

    # ---- assessments -------------------------------------------------
    def create_attempt(self, kind: str, scope: str) -> int:
        with self.transaction() as c:
            cur = c.execute(
                "INSERT INTO attempts (kind, scope, started_at) VALUES (?, ?, ?)", (kind, scope, now())
            )
            return int(cur.lastrowid)

    def record_answer(
        self,
        attempt_id: int,
        question_id: str,
        domain_id: str,
        task_id: str,
        topic: str,
        selected: list[str],
        is_correct: bool,
    ) -> None:
        with self.transaction() as c:
            c.execute(
                "INSERT INTO answers (attempt_id, question_id, domain_id, task_id, topic, selected, "
                "is_correct, answered_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (attempt_id, question_id, domain_id, task_id, topic, json.dumps(selected), int(is_correct), now()),
            )

    def finish_attempt(
        self, attempt_id: int, total: int, correct: int, scaled_score: int | None, duration_s: int
    ) -> None:
        pct = round(100.0 * correct / total, 1) if total else 0.0
        with self.transaction() as c:
            c.execute(
                "UPDATE attempts SET finished_at = ?, total = ?, correct = ?, score_pct = ?, "
                "scaled_score = ?, duration_s = ? WHERE id = ?",
                (now(), total, correct, pct, scaled_score, duration_s, attempt_id),
            )

    def discard_attempt(self, attempt_id: int) -> None:
        with self.transaction() as c:
            c.execute("DELETE FROM answers WHERE attempt_id = ?", (attempt_id,))
            c.execute("DELETE FROM attempts WHERE id = ?", (attempt_id,))

    def attempts(self, limit: int = 50) -> list[Attempt]:
        rows = self.conn.execute(
            "SELECT * FROM attempts WHERE finished_at IS NOT NULL ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [Attempt(**dict(row)) for row in rows]

    def answers(self, domain_id: str | None = None) -> list[sqlite3.Row]:
        sql = (
            "SELECT a.* FROM answers a JOIN attempts t ON t.id = a.attempt_id "
            "WHERE t.finished_at IS NOT NULL"
        )
        params: tuple = ()
        if domain_id:
            sql += " AND a.domain_id = ?"
            params = (domain_id,)
        return self.conn.execute(sql + " ORDER BY a.id", params).fetchall()

    def latest_answer_by_question(self) -> dict[str, sqlite3.Row]:
        """Most recent answer per question (used for the review queue)."""
        latest: dict[str, sqlite3.Row] = {}
        for row in self.answers():
            latest[row["question_id"]] = row
        return latest

    # ---- bookmarks ---------------------------------------------------
    def add_bookmark(self, kind: str, ref: str, section: int | None = None, note: str = "") -> None:
        with self.transaction() as c:
            c.execute(
                "INSERT INTO bookmarks (kind, ref, section, note, created_at) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT (kind, ref, section) DO UPDATE SET note = excluded.note",
                (kind, ref, section, note, now()),
            )

    def remove_bookmark(self, bookmark_id: int) -> bool:
        with self.transaction() as c:
            cur = c.execute("DELETE FROM bookmarks WHERE id = ?", (bookmark_id,))
            return cur.rowcount > 0

    def bookmarks(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM bookmarks ORDER BY created_at DESC, id DESC").fetchall()

    # ---- maintenance -------------------------------------------------
    def reset(self) -> None:
        with self.transaction() as c:
            for table in ("answers", "attempts", "lesson_progress", "lab_progress", "lab_runs", "bookmarks", "state"):
                c.execute(f"DELETE FROM {table}")
