---
description: Explain a course lesson (or one section) the way the academy teaches it, with exam traps
argument-hint: <lesson-id> [section-number]
---
Explain lesson $ARGUMENTS from this course.

1. Find the lesson in `curriculum/syllabus.yaml` and read its Markdown file in `curriculum/`. If a section number is
   given, focus on that section but use the rest of the lesson for context.
2. Explain the core ideas from first principles, then how AWS implements them, with one concrete example from the
   lesson's scenario.
3. List the exam traps: the distinctions the MLA-C02 exam likes to test here, and anything that differs between
   MLA-C01 and MLA-C02. Mark beyond-exam material [Advanced].
4. End with three short check-your-understanding questions. Do NOT give their answers unless asked.

Do not reveal answers hidden in `<details>` blocks of the lesson. Do not run anything that calls AWS.
