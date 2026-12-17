# Writing a lesson

Lessons live in `curriculum/domain-N/<ID>-<slug>.md` and are registered in `curriculum/syllabus.yaml` (id, title,
module, task statements, topics, minutes, lab, exam scope). The CLI pages through sections and `tests/` checks the
structure, so follow the format exactly.

## Header

```markdown
# D2-L05 · Hyperparameter Tuning and Regularization

> **Domain 2 · Task 2.2 Train and refine models** · ~60 minutes · Lab: `D2-L05-LAB`
> Exam scope: MLA-C02 and MLA-C01. Content marked **[Advanced]** goes beyond the exam.
```

## The 16 sections

Every lesson has these second-level headings, numbered and in this order:

1. Lesson overview: why this matters and which exam questions it answers
2. Learning objectives: numbered, each one testable
3. Technical foundations: the concepts, from first principles
4. Detailed explanations: service behaviour, limits, trade-offs, the exam's favourite distinctions
5. AWS service architecture: which services, how they connect, what each is responsible for
6. Python implementation: runnable code (boto3, SageMaker SDK v2 names where the exam uses them)
7. AWS CLI implementation: the same operations with the AWS CLI
8. Architecture diagram: Mermaid
9. Practical engineering scenario: a realistic decision with constraints and the reasoning
10. Hands-on lab: what the lab does and how to run it (`aws-ml-course lab run <ID>`)
11. Common mistakes
12. Troubleshooting: symptom → cause → fix
13. Certification examination questions: exam-style questions with answers inside `<details>` blocks
14. Knowledge assessment: short questions to check understanding, answers in `<details>`
15. Key takeaways
16. Official documentation and references: docs.aws.amazon.com links (the question bank copies these)

## Rules

- **Label scope.** Mark MLA-C02-only material **(C02)** and anything beyond the exam **[Advanced]**. Lessons whose
  syllabus `exam` field is `c01-only` say so in the header.
- **Hide answers.** Put answers in `<details><summary>Answer</summary>...</details>`. The CLI hides them until asked.
- **No credentials.** Examples use the default credential chain, placeholders such as `<account-id>`, and
  `111122223333` as the account ID.
- **Cost honesty.** Any command that creates a billable resource states it and shows the cleanup command.
- **Verify facts** that change (limits, quotas, instance types, prices, service names) against AWS documentation and
  link the page in section 16. Approximate prices are labelled as approximate.
- **Plain, direct English.** Short sentences, active voice, concrete numbers.

Run `uv run pytest tests/test_curriculum.py` after editing.
