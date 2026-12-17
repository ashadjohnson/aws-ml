"""Readiness formula, status bands and weak-area ranking (see docs/readiness.md)."""
import pytest

from aws_ml_course import progress
from aws_ml_course.labs import discover_labs


def lab_ids():
    return [lab.id for lab in discover_labs()]


def answer(db, n, domain="D1", task="1.1", topic="s3", correct=True):
    attempt = db.create_attempt("quiz", "test")
    for i in range(n):
        ok = correct(i) if callable(correct) else correct
        db.record_answer(attempt, f"{domain}-{task}-{i}", domain, task, topic, ["A"], ok)
    db.finish_attempt(attempt, n, n, None, 1)


def test_recency_accuracy_weights_recent_answers_more():
    assert progress.recency_accuracy([]) == 0.0
    assert progress.recency_accuracy([True] * 5) == pytest.approx(1.0)
    improving = [False] * 10 + [True] * 10
    declining = [True] * 10 + [False] * 10
    assert progress.recency_accuracy(improving) > 0.5 > progress.recency_accuracy(declining)


def test_recency_window_forgets_old_answers():
    flags = [False] * 500 + [True] * progress.WINDOW
    assert progress.recency_accuracy(flags) == pytest.approx(1.0)


def test_fresh_learner_is_not_assessed(course, db):
    r = progress.compute_readiness(course, db, lab_ids())
    assert r.status == "Not assessed" and r.overall == 0 and r.answered == 0


def test_perfect_answers_without_coverage_cap_readiness(course, db):
    for d in ("D1", "D2", "D3", "D4"):
        answer(db, progress.FULL_CONFIDENCE_ANSWERS, domain=d)
    r = progress.compute_readiness(course, db, lab_ids())
    # 75% accuracy component, 0% coverage component
    assert r.overall == pytest.approx(75.0)
    assert r.status == "Approaching readiness"


def test_full_coverage_and_accuracy_is_exam_ready(course, db):
    for d in ("D1", "D2", "D3", "D4"):
        answer(db, progress.FULL_CONFIDENCE_ANSWERS, domain=d)
    for lesson in course.lessons:
        db.complete_lesson(lesson.id)
    for lab in lab_ids():
        db.validate_lab(lab, {})
    r = progress.compute_readiness(course, db, lab_ids())
    assert r.overall == pytest.approx(100.0) and r.status == "Exam ready"


def test_low_confidence_discounts_accuracy(course, db):
    answer(db, 5, domain="D1")
    d1 = next(d for d in progress.compute_readiness(course, db, lab_ids()).domains if d.domain_id == "D1")
    assert d1.confidence == pytest.approx(5 / progress.FULL_CONFIDENCE_ANSWERS)
    assert d1.readiness < 75 * 0.3


def test_weak_areas_rank_by_severity(course, db):
    answer(db, 10, task="1.2", topic="glue", correct=False)
    answer(db, 3, task="2.3", topic="metrics", domain="D2", correct=False)
    answer(db, 10, task="1.1", topic="s3", correct=True)
    areas = progress.weak_areas(course, db)
    keys = [(a.kind, a.key) for a in areas]
    assert ("topic", "s3") not in keys
    assert keys.index(("topic", "glue")) < keys.index(("topic", "metrics"))
    glue = next(a for a in areas if a.key == "glue")
    assert glue.severity == pytest.approx(__import__("math").log1p(10))


def test_weak_areas_need_minimum_answers(course, db):
    answer(db, 1, task="4.3", topic="iam", domain="D4", correct=False)
    assert progress.weak_areas(course, db, min_answers=2) == []
