"""Curriculum integrity: the syllabus, the 38 lesson files and their 16-section structure."""
import pytest

from aws_ml_course.lessons import REQUIRED_SECTIONS, parse_lesson, structure_problems

EXPECTED_WEIGHTS = {"D1": 28, "D2": 24, "D3": 24, "D4": 24}          # MLA-C02
EXPECTED_TASKS = {"1.1", "1.2", "1.3", "2.1", "2.2", "2.3", "3.1", "3.2", "3.3", "4.1", "4.2", "4.3"}


def test_domains_and_weights(course):
    assert {d.id: d.weight for d in course.domains} == EXPECTED_WEIGHTS
    assert sum(d.weight for d in course.domains) == 100


def test_task_statements(course):
    assert {t.id for t in course.task_statements} == EXPECTED_TASKS


def test_lesson_count_and_unique_ids(course):
    ids = [lesson.id for lesson in course.lessons]
    assert len(ids) == 38
    assert len(set(ids)) == len(ids)


def test_every_task_statement_is_taught(course):
    for task in EXPECTED_TASKS:
        assert course.lessons_for_task(task), f"no lesson covers task {task}"


def test_every_module_has_lessons(course):
    for module in course.modules:
        assert module.lessons, module.id


@pytest.mark.parametrize("index", range(38))
def test_lesson_file_structure(course, index):
    lesson = course.lessons[index]
    assert lesson.path.exists(), f"{lesson.id}: missing {lesson.path}"
    parsed = parse_lesson(lesson.path)
    assert structure_problems(parsed) == [], f"{lesson.id}: {structure_problems(parsed)}"
    assert len(parsed.sections) == len(REQUIRED_SECTIONS) == 16
    assert lesson.id in parsed.title if hasattr(parsed, "title") else True
    references = parsed.section(16).body
    assert "https://" in references, f"{lesson.id}: section 16 has no links"
    exam_questions = parsed.section(13).body
    assert "<details>" in exam_questions.lower(), f"{lesson.id}: exam question answers must be hidden in <details>"


def test_lessons_reference_existing_labs(course):
    from aws_ml_course.labs import discover_labs

    lab_ids = {lab.id for lab in discover_labs()}
    for lesson in course.lessons:
        if lesson.lab:
            assert lesson.lab in lab_ids, f"{lesson.id} points to unknown lab {lesson.lab}"


def test_projects_exist(course):
    assert [p.id for p in course.projects] == ["P1", "P2", "P3", "P4", "P5"]
    for project in course.projects:
        assert (project.directory / "project.yaml").exists()


def test_no_hardcoded_credentials_in_content():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    pattern = re.compile(r"AKIA[0-9A-Z]{16}|aws_secret_access_key\s*=\s*[A-Za-z0-9/+]{20,}")
    offenders = [str(p) for folder in ("curriculum", "labs", "projects", "src", "docs") for p in (root / folder).rglob("*")
                 if p.is_file() and "output" not in p.parts and p.suffix in {".md", ".py", ".tf", ".yaml", ".json"}
                 and pattern.search(p.read_text(errors="ignore"))]
    assert offenders == []
