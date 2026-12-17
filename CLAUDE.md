# CLAUDE.md

Guidance for Claude Code (and humans) working in this repository: the AWS Machine Learning Engineer Academy, a
terminal course for the AWS Certified Machine Learning Engineer – Associate exam (MLA-C02, keeping MLA-C01 depth).

## Layout

- `src/aws_ml_course/`: the `aws-ml-course` CLI (Typer + Rich), engines and SQLite persistence. See `docs/architecture.md`.
- `curriculum/`: `syllabus.yaml` (source of truth for structure) and 38 lessons in the 16-section format.
- `labs/domain-N/lab-XX-name/` and `projects/project-0N-name/`: manifests (`lab.yaml` / `project.yaml`), `src/`, `validate.py`, README.
- `assessments/`: question bank YAML and exam blueprints.
- `docs/`: architecture, AWS safety, readiness, Claude integration, authoring guides.
- `tutoring/` (on its own branch) is separate tutoring material: do not modify it from here.

## Commands

```bash
uv sync                                   # install (dev group includes pytest)
uv run aws-ml-course doctor               # environment check
uv run pytest -m "not slow"               # fast suite (~1 minute)
uv run pytest -m slow -k D3-L01           # run one lab end to end
AWS_ML_COURSE_DATA=/tmp/mla uv run aws-ml-course lab validate D3-L01-LAB   # never touch the real progress DB in tests
```

## Non-negotiable rules

1. **Never create, change or delete AWS resources** while working on the repository. Do not run steps with `--aws`
   or scripts ending in `_aws.py` unless the user explicitly asks, and then only after showing what they create.
2. **No credentials or secrets** in code, docs, tests or commits. Use the default credential chain and `111122223333`.
3. **Every AWS step** is opt-in (`aws: true`), states its cost (`creates`), asks for confirmation
   (`require_aws_confirmation` / `labkit.aws_client`), is tagged (`tags_list`) and has a cleanup.
4. **The course must work without AWS, an API key or Claude.** Claude features stay optional.
5. **Label scope:** **(C02)** for MLA-C02-only material, **[Advanced]** for beyond-exam material.
6. **Questions are original and unofficial.** Never reproduce real exam questions.
7. **Lessons keep the 16 numbered sections** listed in `docs/authoring/lesson-guidelines.md`.
8. **SageMaker serving:** the scikit-learn container is 1.2; train in the container (`train_sklearn_in_container`) and
   keep handler code Python 3.8 compatible. Labs use SageMaker Python SDK v2 APIs (`sagemaker<3`).

## Conventions

- Lab outputs go to `output/` (git-ignored) via `labkit.out()`; validation uses `labkit.Checks`.
- Seed all randomness. Validators check behaviour and relationships, not exact numbers.
- Plain, direct English in learner-facing text; approximate prices are labelled approximate.
- After changing content, run the fast suite. After changing a lab or project, run it with `-m slow -k <ID>`.
- Record progress and remaining work in `BUILD_STATUS.md`.
