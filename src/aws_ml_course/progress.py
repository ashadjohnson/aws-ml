"""Progress analytics: course completion, exam readiness, and weak areas.

Exam readiness model (shown by ``aws-ml-course progress --explain``)
---------------------------------------------------------------------
For each domain *d*:

* ``accuracy_d``   – recency-weighted share of correct answers in domain *d*.
  The newest answer has weight 1, the one before 0.95, then 0.95², … so old
  mistakes fade as you improve. Only the latest 60 answers count.
* ``confidence_d`` – ``min(1, answered_d / 20)``. Twenty answered questions in a
  domain are needed before its accuracy is trusted fully.
* ``coverage_d``   – share of that domain's lessons completed and labs validated.

``readiness_d = 100 × (0.75 × accuracy_d × confidence_d + 0.25 × coverage_d)``

Overall readiness is the exam-weighted average of the domain scores using the
official domain weights (28/24/24/24 for MLA-C02). Assessment performance
dominates because the exam measures applied judgement, but coverage keeps the
score honest when you have only seen a few questions.

Status bands: fewer than 10 answers → *Not assessed*; < 55 → *Not ready*;
55–69 → *Developing*; 70–79 → *Approaching readiness*; ≥ 80 and every domain
≥ 70 → *Exam ready*.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from .curriculum import Course
from .database import Database

DECAY = 0.95
WINDOW = 60
FULL_CONFIDENCE_ANSWERS = 20
MIN_ANSWERS_FOR_ASSESSMENT = 10
WEAK_THRESHOLD = 0.70


@dataclass
class DomainProgress:
    domain_id: str
    title: str
    weight: int
    lessons_done: int
    lessons_total: int
    labs_done: int
    labs_total: int
    answered: int
    accuracy: float  # 0..1, recency weighted
    confidence: float
    readiness: float  # 0..100

    @property
    def coverage(self) -> float:
        total = self.lessons_total + self.labs_total
        return (self.lessons_done + self.labs_done) / total if total else 0.0


@dataclass
class Readiness:
    overall: float
    status: str
    domains: list[DomainProgress]
    answered: int


def recency_accuracy(flags: list[bool]) -> float:
    """Recency-weighted accuracy; ``flags`` ordered oldest → newest."""
    recent = flags[-WINDOW:]
    if not recent:
        return 0.0
    weights = [DECAY ** (len(recent) - 1 - i) for i in range(len(recent))]
    return sum(w for w, ok in zip(weights, recent) if ok) / sum(weights)


def lab_domain(lab_id: str) -> str:
    return lab_id.split("-")[0].upper()


def compute_readiness(course: Course, db: Database, lab_ids: list[str]) -> Readiness:
    completed = db.completed_lessons()
    validated = db.validated_labs()
    answers = db.answers()
    by_domain: dict[str, list[bool]] = defaultdict(list)
    for row in answers:
        by_domain[row["domain_id"]].append(bool(row["is_correct"]))

    domains = []
    for domain in course.domains:
        lesson_ids = [lesson.id for lesson in domain.lessons]
        domain_labs = [lab for lab in lab_ids if lab_domain(lab) == domain.id]
        flags = by_domain.get(domain.id, [])
        accuracy = recency_accuracy(flags)
        confidence = min(1.0, len(flags) / FULL_CONFIDENCE_ANSWERS)
        lessons_done = sum(1 for lid in lesson_ids if lid in completed)
        labs_done = sum(1 for lab in domain_labs if lab in validated)
        total = len(lesson_ids) + len(domain_labs)
        coverage = (lessons_done + labs_done) / total if total else 0.0
        readiness = 100 * (0.75 * accuracy * confidence + 0.25 * coverage)
        domains.append(
            DomainProgress(
                domain.id, domain.title, domain.weight, lessons_done, len(lesson_ids),
                labs_done, len(domain_labs), len(flags), accuracy, confidence, readiness,
            )
        )
    weight_sum = sum(d.weight for d in domains)
    overall = sum(d.readiness * d.weight for d in domains) / weight_sum
    answered = len(answers)
    if answered < MIN_ANSWERS_FOR_ASSESSMENT:
        status = "Not assessed"
    elif overall >= 80 and all(d.readiness >= 70 for d in domains):
        status = "Exam ready"
    elif overall >= 70:
        status = "Approaching readiness"
    elif overall >= 55:
        status = "Developing"
    else:
        status = "Not ready"
    return Readiness(round(overall, 1), status, domains, answered)


def overall_completion(course: Course, db: Database, lab_ids: list[str]) -> float:
    completed = db.completed_lessons()
    validated = db.validated_labs()
    done = sum(1 for lesson in course.lessons if lesson.id in completed) + sum(1 for lab in lab_ids if lab in validated)
    total = len(course.lessons) + len(lab_ids)
    return round(100 * done / total, 1) if total else 0.0


@dataclass
class WeakArea:
    kind: str  # "topic" | "task"
    key: str
    answered: int
    accuracy: float
    severity: float
    lessons: list[str]


def weak_areas(course: Course, db: Database, min_answers: int = 2, limit: int = 10) -> list[WeakArea]:
    """Rank topics and task statements by how much they need review."""
    by_topic: dict[str, list[bool]] = defaultdict(list)
    by_task: dict[str, list[bool]] = defaultdict(list)
    for row in db.answers():
        by_topic[row["topic"]].append(bool(row["is_correct"]))
        by_task[row["task_id"]].append(bool(row["is_correct"]))

    areas: list[WeakArea] = []
    for kind, groups in (("topic", by_topic), ("task", by_task)):
        for key, flags in groups.items():
            if len(flags) < min_answers:
                continue
            acc = recency_accuracy(flags)
            if acc >= WEAK_THRESHOLD:
                continue
            severity = (1 - acc) * math.log1p(len(flags))
            if kind == "topic":
                lessons = [lesson.id for lesson in course.lessons_for_topic(key)]
            else:
                lessons = [lesson.id for lesson in course.lessons_for_task(key)]
            areas.append(WeakArea(kind, key, len(flags), acc, severity, lessons))
    areas.sort(key=lambda a: a.severity, reverse=True)
    return areas[:limit]
