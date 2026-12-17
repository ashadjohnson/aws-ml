# Build status

Living record of what is built, how it was verified, and what is left.

## Target exam

MLA-C02 (AWS Certified Machine Learning Engineer – Associate), keeping all MLA-C01 depth. English MLA-C01
retired on 2026-09-28. The course owner made this decision on 2026-12-16. Material that only C02 covers is
labelled **(C02)**. Material beyond the exam is labelled **[Advanced]**.

## Phase status

| Phase | Status | Contents |
|---|---|---|
| 1 Foundation | done | `aws-ml-course` package (Typer + Rich), dashboard and menu 1–8, SQLite progress, YAML settings, `doctor` |
| 2 Curriculum | done | 4 domains, 12 task statements, 38 lessons in the 16-section format, `syllabus.yaml`, `resources.yaml` |
| 3 Labs | done | 17 labs (5 / 4 / 4 / 4 per domain), lab engine with run, validate and cleanup |
| 4 Assessment | done | 143 original questions in 6 types, quizzes, mini, domain and full exams (65 questions, 130 minutes), review queue, weak areas, readiness |
| 5 Capstones | done | P1 data engineering, P2 model development, P3 model deployment, P4 MLOps, P5 secure ML operations |
| 6 Docs and tests | done | README, docs/, CLAUDE.md, `.claude/commands`, 244 tests, acceptance test |

## Verification (2026-12-17)

- `uv run pytest -m "not slow"`: 222 passed in about 5 seconds.
- `uv run pytest -m slow`: 22 passed in about 2.5 minutes. Every lab and project runs its local steps and its validator passes.
- Acceptance: a fresh clone followed by `uv sync`, `uv pip install -e .` and `aws-ml-course` shows the dashboard and menu.
- `uv build` produces a wheel with the curriculum, labs, projects, assessments, datasets and docs. Installed into a clean
  venv, `syllabus` and `doctor` work from any directory.

## Not verified here (needs your machine or AWS account)

- **AWS steps were not run.** Every AWS step is opt-in and asks for confirmation. They are written against
  boto3 and SageMaker Python SDK v2 (`sagemaker<3`). The P4 SageMaker Pipeline definition was rendered offline with
  SDK 2.257, but nothing was created in a real account.
- **Terraform** passes `terraform fmt` only. The provider registry is blocked from the build container, so `terraform
  validate` and `plan` still need to run on your machine.
- **Documentation links** (249 unique) were not checked because the build container cannot reach docs.aws.amazon.com.
  Run `uv run python scripts/check_links.py` on your machine.
- MLA-C02 reaches general availability on 2027-01-14. Recheck the exam guide then for changes in wording.

## Known behaviour

- P4 `cicd.py --rollback prod` returns production to v1, so P4 validation then reports 18/19 until you deploy again.
- The P5 guardrail simulation misses 1 of its 14 cases (an obfuscated prompt injection) on purpose, as a teaching point.

## Possible next steps

1. Run the AWS steps of one lab (for example `aws-ml-course lab run D1-L01-LAB --aws`), then `lab cleanup --aws`.
2. Run `terraform validate` in each `terraform/` folder.
3. Grow the question bank, using `aws-ml-course claude questions` drafts reviewed against `docs/authoring/question-guidelines.md`.
