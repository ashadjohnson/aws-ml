"""Question bank integrity, selection and the exam blueprint."""
import random
from collections import Counter

from aws_ml_course.assessments import (QUESTION_TYPES, UNOFFICIAL_NOTICE, allocate_by_weight, load_blueprint,
                                       resolve_scope, select_questions)


def test_bank_loads_and_is_large_enough(bank):
    assert len(bank) >= 130


def test_ids_unique(bank):
    ids = [q.id for q in bank]
    assert len(ids) == len(set(ids))


def test_every_lesson_has_three_questions(bank, course):
    counts = Counter(lesson for q in bank for lesson in q.lessons)
    thin = {lesson.id: counts[lesson.id] for lesson in course.lessons if counts[lesson.id] < 3}
    assert thin == {}


def test_every_task_has_easy_medium_hard(bank, course):
    for task in course.task_statements:
        levels = {q.difficulty for q in bank if q.task == task.id}
        assert {"easy", "medium", "hard"} <= levels, f"task {task.id} has only {levels}"


def test_question_types_are_varied(bank):
    types = Counter(q.type for q in bank)
    assert set(types) <= set(QUESTION_TYPES)
    assert len(types) >= 5
    assert types["multiple-response"] >= 10 and types["ordering"] >= 3


def test_answer_letters_are_spread(bank):
    letters = Counter(q.answer[0] for q in bank if len(q.answer) == 1)
    total = sum(letters.values())
    assert max(letters.values()) / total < 0.4, letters


def test_questions_have_explanations_and_references(bank):
    assert all(q.explanation and q.concept for q in bank)
    with_refs = sum(1 for q in bank if q.references)
    assert with_refs / len(bank) > 0.9


def test_domain_mix_roughly_matches_weights(bank):
    share = Counter(q.domain for q in bank)
    # Every domain is well stocked and no domain dwarfs another (D1 carries the most exam weight).
    assert min(share.values()) >= 30
    assert max(share.values()) / min(share.values()) < 1.3


def test_full_exam_allocation_matches_blueprint(bank, course):
    blueprint = load_blueprint("full", "blueprint")
    weights = {d.id: d.weight for d in course.domains}
    allocation = allocate_by_weight(65, weights)
    assert allocation == {"D1": 18, "D2": 16, "D3": 16, "D4": 15}
    chosen = select_questions(bank, 65, random.Random(1), domain_weights=weights)
    assert len(chosen) == 65 and len({q.id for q in chosen}) == 65
    assert Counter(q.domain for q in chosen) == Counter(allocation)
    assert blueprint


def test_selection_is_reproducible_with_seed(bank):
    a = [q.id for q in select_questions(bank, 10, random.Random(42))]
    b = [q.id for q in select_questions(bank, 10, random.Random(42))]
    assert a == b


def test_scopes(course, bank):
    for scope in ("D2", "2.3", "D1-L03"):
        resolved = resolve_scope(scope, course)
        pool = [q for q in bank if resolved.predicate(q)]
        assert pool, scope


def test_unofficial_notice():
    assert "unofficial" in UNOFFICIAL_NOTICE.lower() and "MLA-C02" in UNOFFICIAL_NOTICE
