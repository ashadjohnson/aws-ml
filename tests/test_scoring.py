"""Scoring, response parsing and allocation rules of the assessment engine."""
import random

import pytest

from aws_ml_course import assessments as qa


def make(qtype="multiple-choice", answer=("B",), options="ABCD"):
    return qa.Question(
        id="T-1", domain="D1", task="1.1", topic="t", difficulty="easy", type=qtype,
        question="q", options={o: o.lower() for o in options}, answer=tuple(answer), explanation="e",
        objective="", services=[], lessons=[], why_wrong={}, concept="", references=[],
    )


@pytest.mark.parametrize("correct,total,expected", [(0, 10, 100), (10, 10, 1000), (0, 0, 100)])
def test_scaled_score_bounds(correct, total, expected):
    assert qa.scaled_score(correct, total) == expected


def test_scaled_score_pass_mark_near_69_percent():
    assert qa.scaled_score(69, 100) <= 721 and qa.scaled_score(70, 100) >= 720
    assert qa.scaled_score(45, 65) == 723  # ≈ 69% of a full exam


def test_parse_single_choice():
    q = make()
    assert qa.parse_response("b", q) == ["B"]
    assert qa.parse_response(" B ", q) == ["B"]
    assert qa.parse_response("", q) is None
    assert qa.parse_response("Z", q) is None      # not an option
    assert qa.parse_response("AB", q) is None     # wrong count


def test_parse_multiple_response_is_order_free():
    q = make(answer=("A", "C"))
    assert qa.parse_response("c,a", q) == ["A", "C"]
    assert qa.parse_response("a", q) is None
    assert q.is_multi and q.check(["C", "A"]) and not q.check(["A", "B"])


def test_ordering_requires_every_letter_once_and_order_matters():
    q = make(qtype="ordering", answer=("C", "A", "B"), options="ABC")
    assert qa.parse_response("CAB", q) == ["C", "A", "B"]
    assert qa.parse_response("CA", q) is None
    assert qa.parse_response("CAA", q) is None
    assert q.check(["C", "A", "B"]) and not q.check(["A", "B", "C"])


def test_allocate_by_weight_matches_full_exam():
    alloc = qa.allocate_by_weight(65, {"D1": 28, "D2": 24, "D3": 24, "D4": 24})
    assert sum(alloc.values()) == 65
    assert alloc["D1"] == 18 and sorted(alloc.values()) == [15, 16, 16, 18]


@pytest.mark.parametrize("total", [1, 7, 20, 65, 100])
def test_allocate_always_sums_to_total(total):
    assert sum(qa.allocate_by_weight(total, {"a": 1, "b": 2, "c": 3.5}).values()) == total


def test_adaptive_sampling_prefers_missed_questions(bank):
    pool = bank[:40]
    history = {q.id: True for q in pool}
    missed = pool[0].id
    history[missed] = False
    hits = sum(
        missed in {q.id for q in qa.weighted_sample(pool, 5, random.Random(i), history)} for i in range(300)
    )
    baseline = 300 * 5 / 40
    assert hits > 2 * baseline


def test_select_questions_respects_scope(bank, course):
    scope = qa.resolve_scope("2.3", course)
    chosen = qa.select_questions(bank, 10, random.Random(1), scope)
    assert chosen and all(q.task == "2.3" for q in chosen)
