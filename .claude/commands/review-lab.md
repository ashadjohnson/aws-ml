---
description: Validate a lab or project and review the implementation against its objectives
argument-hint: <lab-or-project-id>
---
Review lab or project $ARGUMENTS.

1. Find its directory with `uv run aws-ml-course labs` / `projects`, then read the manifest (`lab.yaml` or
   `project.yaml`), README, `src/` and `validate.py`.
2. Run its validation without AWS, in a temporary data directory:
   `AWS_ML_COURSE_DATA=$(mktemp -d) uv run aws-ml-course lab validate $ARGUMENTS` (use `project` for P1-P5).
   If outputs are missing, run the local steps first with `lab run` / `project run` (never with `--aws`).
3. Review against the objectives: correctness, whether the validator checks the behaviour that matters, security
   (least privilege, encryption, no secrets), cost (anything left running, missing cleanup), and the repository rules
   in CLAUDE.md.
4. Report findings ordered by severity with file:line references and concrete fixes. Do not apply changes unless asked.
