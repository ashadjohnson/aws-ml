"""Course structure: domains, modules, lessons and projects loaded from syllabus.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from .configuration import SYLLABUS_RELATIVE, content_root


@dataclass(frozen=True)
class TaskStatement:
    id: str
    title: str
    domain_id: str


@dataclass(frozen=True)
class Lesson:
    id: str
    title: str
    file: str
    minutes: int
    tasks: tuple[str, ...]
    topics: tuple[str, ...]
    services: tuple[str, ...]
    lab: str | None
    module_id: str
    domain_id: str
    index: int  # global position in the course, 0-based
    exam: str = "core"  # core (C01 + C02) | c02-new | c01-only

    @property
    def path(self) -> Path:
        return content_root() / "curriculum" / self.file


@dataclass(frozen=True)
class Module:
    id: str
    title: str
    tasks: tuple[str, ...]
    domain_id: str
    lessons: tuple[Lesson, ...]


@dataclass(frozen=True)
class Domain:
    id: str
    number: int
    title: str
    short_title: str
    weight: int
    task_statements: tuple[TaskStatement, ...]
    modules: tuple[Module, ...]

    @property
    def lessons(self) -> list[Lesson]:
        return [lesson for module in self.modules for lesson in module.lessons]


@dataclass(frozen=True)
class Project:
    id: str
    title: str
    path: str
    domains: tuple[str, ...]

    @property
    def directory(self) -> Path:
        return content_root() / "projects" / self.path


@dataclass
class Course:
    id: str
    title: str
    certification: str
    certification_name: str
    version: str
    also_covers: str
    exam: dict
    domains: list[Domain]
    projects: list[Project] = field(default_factory=list)

    # ---- lookups -----------------------------------------------------
    @property
    def lessons(self) -> list[Lesson]:
        return [lesson for domain in self.domains for lesson in domain.lessons]

    @property
    def modules(self) -> list[Module]:
        return [module for domain in self.domains for module in domain.modules]

    @property
    def task_statements(self) -> list[TaskStatement]:
        return [ts for domain in self.domains for ts in domain.task_statements]

    def domain(self, domain_id: str) -> Domain:
        key = normalize_domain_id(domain_id)
        for domain in self.domains:
            if domain.id == key:
                return domain
        raise KeyError(f"Unknown domain {domain_id!r}. Use D1, D2, D3 or D4.")

    def lesson(self, lesson_id: str) -> Lesson:
        key = lesson_id.strip().upper()
        for lesson in self.lessons:
            if lesson.id == key:
                return lesson
        raise KeyError(f"Unknown lesson {lesson_id!r}. Run `aws-ml-course syllabus` to list lessons.")

    def module(self, module_id: str) -> Module:
        key = module_id.strip().upper()
        for module in self.modules:
            if module.id == key:
                return module
        raise KeyError(f"Unknown module {module_id!r}.")

    def task_statement(self, task_id: str) -> TaskStatement:
        for ts in self.task_statements:
            if ts.id == task_id:
                return ts
        raise KeyError(f"Unknown task statement {task_id!r}.")

    def project(self, project_id: str) -> Project:
        key = project_id.strip().upper()
        if key.isdigit():
            key = f"P{int(key)}"
        for project in self.projects:
            if project.id == key:
                return project
        raise KeyError(f"Unknown project {project_id!r}. Use P1..P5.")

    def next_lesson(self, lesson_id: str | None) -> Lesson | None:
        lessons = self.lessons
        if lesson_id is None:
            return lessons[0]
        current = self.lesson(lesson_id)
        return lessons[current.index + 1] if current.index + 1 < len(lessons) else None

    def previous_lesson(self, lesson_id: str) -> Lesson | None:
        current = self.lesson(lesson_id)
        return self.lessons[current.index - 1] if current.index > 0 else None

    def lessons_for_task(self, task_id: str) -> list[Lesson]:
        return [lesson for lesson in self.lessons if task_id in lesson.tasks]

    def lessons_for_topic(self, topic: str) -> list[Lesson]:
        return [lesson for lesson in self.lessons if topic in lesson.topics]

    @property
    def total_minutes(self) -> int:
        return sum(lesson.minutes for lesson in self.lessons)


def normalize_domain_id(value: str) -> str:
    text = value.strip().upper()
    if text.isdigit():
        text = f"D{text}"
    if text.startswith("DOMAIN"):
        text = "D" + text.removeprefix("DOMAIN").strip(" -_")
    return text


def _build(raw: dict) -> Course:
    meta = raw["course"]
    domains: list[Domain] = []
    index = 0
    for d in raw["domains"]:
        tasks = tuple(TaskStatement(str(t["id"]), t["title"], d["id"]) for t in d["task_statements"])
        modules = []
        for m in d["modules"]:
            lessons = []
            for lesson in m["lessons"]:
                lessons.append(
                    Lesson(
                        id=lesson["id"],
                        title=lesson["title"],
                        file=lesson["file"],
                        minutes=int(lesson.get("minutes", 45)),
                        tasks=tuple(str(t) for t in lesson.get("tasks", [])),
                        topics=tuple(lesson.get("topics", [])),
                        services=tuple(lesson.get("services", [])),
                        lab=lesson.get("lab"),
                        module_id=m["id"],
                        domain_id=d["id"],
                        index=index,
                        exam=lesson.get("exam", "core"),
                    )
                )
                index += 1
            modules.append(
                Module(m["id"], m["title"], tuple(str(t) for t in m.get("tasks", [])), d["id"], tuple(lessons))
            )
        domains.append(
            Domain(
                id=d["id"],
                number=int(d["number"]),
                title=d["title"],
                short_title=d.get("short_title", d["title"]),
                weight=int(d["weight"]),
                task_statements=tasks,
                modules=tuple(modules),
            )
        )
    projects = [
        Project(p["id"], p["title"], p["path"], tuple(p.get("domains", []))) for p in raw.get("projects", [])
    ]
    return Course(
        id=meta["id"],
        title=meta["title"],
        certification=meta["certification"],
        certification_name=meta["certification_name"],
        version=str(meta["version"]),
        also_covers=str(meta.get("also_covers", "")),
        exam=meta.get("exam", {}),
        domains=domains,
        projects=projects,
    )


@lru_cache(maxsize=4)
def _load_cached(path: str, mtime: float) -> Course:  # mtime busts the cache on edits
    return _build(yaml.safe_load(Path(path).read_text()))


def load_course(root: Path | None = None) -> Course:
    base = root or content_root()
    path = base / SYLLABUS_RELATIVE
    return _load_cached(str(path), path.stat().st_mtime)
