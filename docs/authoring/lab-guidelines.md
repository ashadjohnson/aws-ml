# Building a lab or project

A lab lives in `labs/domain-N/lab-XX-name/`, a project in `projects/project-0N-name/`.

```
lab-XX-name/
  lab.yaml        # (project.yaml for projects) the manifest the CLI reads
  README.md       # objectives, prerequisites, packages, permissions, files, steps, walkthrough,
                  # expected output, validation, exercises, troubleshooting, cleanup, cost
  src/            # scripts run by the steps
  validate.py     # labkit.Checks; exit code 0 only if every check passes
  terraform/      # optional [Advanced] infrastructure
```

## Manifest

```yaml
id: D3-L01-LAB
title: Package a model for SageMaker hosting - ...
domain: D3
lesson: D3-L01              # labs only; projects use domains: [D3, D4]
estimated_minutes: 45
billable: false             # computed true if any step is billable
objectives: [...]
prerequisites: [...]
packages: [...]
aws_permissions: [...]      # only what the optional AWS steps need
steps:
  - name: Train and package the model
    run: python src/train.py
  - name: "[Advanced] Deploy a real endpoint"
    run: python src/deploy_endpoint.py
    aws: true
    billable: true
    creates: ["real-time endpoint on ml.m5.large (~$0.115/hour), deleted after the smoke test"]
validate: python validate.py
cleanup:
  local: python -m aws_ml_course.labkit clean
  aws: python src/cleanup_aws.py
expected_output: |
  What a learner should see, with approximate numbers.
```

## Rules

- **Local first.** Every lab must be completable without AWS, on synthetic data from `aws_ml_course.datasets` or
  generated in the lab. AWS steps are extras.
- **Deterministic.** Seed every random generator so `validate.py` can check relationships reliably. Validate
  behaviour and relationships (for example "the canary exposes fewer failures"), not exact floating-point values.
- **AWS steps** call `require_aws_confirmation` (or `labkit.aws_client`), wrap `main` in `aws_guard`, tag resources
  with `tags_list()`, name them with `resource_prefix()`, and have a matching cleanup that asks for `delete`.
- **Write outputs under `output/`** (ignored by git) with `labkit.out()`. Never write outside the lab directory.
- **SageMaker scikit-learn serving** uses the 1.2 container: train with `labkit.train_sklearn_in_container` and keep
  handler code Python 3.8 compatible.
- **Terraform** passes `terraform fmt -check`, uses provider `default_tags`, least-privilege IAM, encryption and
  Block Public Access. State stays local and is ignored by git.

Run `uv run pytest -m slow -k <ID>` to execute the lab end to end and validate it.
