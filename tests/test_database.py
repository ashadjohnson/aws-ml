"""SQLite persistence: lessons, labs, attempts, answers, bookmarks and reset."""


def test_state_roundtrip(db):
    assert db.get_state("missing", "x") == "x"
    db.set_state("current_lesson", "D1-L02")
    db.set_state("current_lesson", "D1-L03")
    assert db.get_state("current_lesson") == "D1-L03"


def test_lesson_lifecycle(db):
    db.start_lesson("D1-L01", 3)
    db.set_lesson_section("D1-L01", 7)
    assert db.lesson_status()["D1-L01"]["last_section"] == 7
    assert "D1-L01" not in db.completed_lessons()
    db.complete_lesson("D1-L01")
    assert db.completed_lessons() == {"D1-L01"}
    db.uncomplete_lesson("D1-L01")
    assert db.completed_lessons() == set()


def test_lab_validation_and_runs(db):
    db.start_lab("D1-L01-LAB")
    db.record_lab_run("D1-L01-LAB", "run", True, "ok")
    assert "D1-L01-LAB" not in db.validated_labs()
    db.validate_lab("D1-L01-LAB", {"passed": 5, "total": 5})
    assert db.validated_labs() == {"D1-L01-LAB"}
    db.mark_lab_cleaned("D1-L01-LAB")
    assert db.lab_status()["D1-L01-LAB"] is not None


def test_attempts_and_answers(db):
    attempt = db.create_attempt("quiz", "Domain 1")
    db.record_answer(attempt, "D1-001", "D1", "1.1", "s3", ["A"], True)
    db.record_answer(attempt, "D1-002", "D1", "1.2", "glue", ["B", "C"], False)
    db.finish_attempt(attempt, total=2, correct=1, scaled_score=None, duration_s=30)
    (row,) = db.attempts()
    assert row.correct == 1 and row.total == 2
    assert len(db.answers()) == 2 and len(db.answers("D2")) == 0
    latest = db.latest_answer_by_question()
    assert latest["D1-002"]["is_correct"] == 0


def test_discarded_attempt_leaves_no_answers(db):
    attempt = db.create_attempt("exam", "mini")
    db.record_answer(attempt, "D1-001", "D1", "1.1", "s3", ["A"], True)
    db.discard_attempt(attempt)
    assert db.attempts() == [] and db.answers() == []


def test_bookmarks_and_reset(db):
    db.add_bookmark("lesson", "D2-L01", 4, "revisit")
    (bm,) = db.bookmarks()
    assert bm["ref"] == "D2-L01"
    assert db.remove_bookmark(bm["id"]) and not db.remove_bookmark(bm["id"])
    db.complete_lesson("D1-L01")
    db.reset()
    assert db.completed_lessons() == set()
