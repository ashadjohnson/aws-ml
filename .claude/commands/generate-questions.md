---
description: Write new unofficial practice questions in the bank format and validate them
argument-hint: <domain|task|lesson-id|topic> <count>
---
Write new practice questions for: $ARGUMENTS

1. Read `docs/authoring/question-guidelines.md`, the lessons in scope, and the existing questions for that scope in
   `assessments/question-bank/` so you do not duplicate them.
2. Write original, exam-style questions (never real exam questions) with explanations, a `why_wrong` entry for every
   wrong option, a one-line `concept`, and docs.aws.amazon.com `references`. Spread correct answers across letters.
3. Save them to `assessments/question-bank/generated/claude-<date>.yaml` under `questions:` with
   `source: generated-unofficial` and new unique ids.
4. Validate: `uv run python -c "from aws_ml_course.assessments import load_bank; print(len(load_bank()))"` and
   `uv run pytest tests/test_question_bank.py -q`. Fix any errors before finishing.
