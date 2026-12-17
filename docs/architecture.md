# Architecture

The academy is a Python package (`src/aws_ml_course`) plus content directories. The package contains no course
content; it finds the content at runtime, so lessons, labs and questions can be edited without touching code.

## Content resolution

`configuration.content_root()` looks for `curriculum/syllabus.yaml` in this order:

1. `AWS_ML_COURSE_HOME`, if set
2. the repository checkout that contains the package (editable install)
3. `aws_ml_course/content/`, which the wheel build fills from the repository (`pyproject.toml`, `force-include`)

Learner state lives outside the content, in `AWS_ML_COURSE_DATA` or `~/.local/share/aws-ml-course/`:
`progress.sqlite3`, `config.yaml` and saved Claude prompts.

## Modules

| Module | Responsibility |
|---|---|
| `cli.py` | Typer application: dashboard, menu and every command. Thin: it calls the engines below and renders with Rich |
| `curriculum.py` | Loads `curriculum/syllabus.yaml` into `Course` → `Domain` → `Module` → `Lesson`, with task statements and projects |
| `lessons.py` | Parses lesson Markdown into the 16 sections, hides `<details>` answers, renders sections |
| `assessments.py` | Question schema and validation, scopes (domain, task, topic, lesson), weighted selection, quiz and exam runners, scoring |
| `database.py` | SQLite schema (versioned with `PRAGMA user_version`), progress, attempts, answers, bookmarks |
| `progress.py` | Completion, readiness model, weak areas |
| `labs.py` | Discovers `lab.yaml` / `project.yaml` manifests, runs steps, validation and cleanup |
| `labkit.py` | Helpers for lab scripts: output paths, tables, `Checks`, confirmation-guarded AWS clients, Terraform runner, container training |
| `aws.py` | Credential status, tags, the confirmation prompt and `require_aws_confirmation` |
| `datasets.py` | Deterministic synthetic datasets (churn, transactions, house prices, sensors, support documents) |
| `claude.py` | Optional Claude prompts: explain, review, generate questions |
| `container_scripts/` | Script-mode trainer for the SageMaker scikit-learn 1.2 container (train where you serve) |

## Lab and project manifests

A manifest (`lab.yaml` or `project.yaml`) declares objectives, prerequisites, packages, AWS permissions, ordered
steps, the validation command, cleanup commands and the expected output. A step has `name`, `run` (a shell command
run from the lab directory), and optionally `aws: true`, `billable: true` and `creates: [...]`.

`aws-ml-course lab run` runs the local steps. With `--aws` it also runs AWS steps: before each billable step it
shows `creates` and asks you to type `yes`, then runs the script with `MLA_AWS_CONFIRMED=1`. Scripts call
`require_aws_confirmation` themselves, so running one directly from a terminal asks too, and running one without a
terminal and without that variable refuses. Deletion always asks, whatever the variable says.

`validate.py` uses `labkit.Checks` and exits non-zero on any failed check. The CLI records a validated lab in SQLite,
and that feeds coverage and readiness.

## Data flow

```mermaid
flowchart LR
  Y[(syllabus.yaml)] --> C[curriculum.py]
  L[(lessons *.md)] --> LS[lessons.py]
  Q[(question bank *.yaml)] --> A[assessments.py]
  M[(lab.yaml / project.yaml)] --> LB[labs.py]
  C & LS & A & LB --> CLI[cli.py]
  CLI <--> DB[(progress.sqlite3)]
  DB --> P[progress.py\nreadiness, weak areas]
  P --> CLI
  CLI -. optional .-> CL[claude.py -> claude -p]
```
