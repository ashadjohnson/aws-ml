# AWS safety model

The course is built so that you can complete it without an AWS account, and so that nothing it does in your account
is a surprise.

## Rules every AWS step follows

1. **Opt-in.** Steps that call AWS are marked `aws: true` in the manifest and skipped unless you pass `--aws`.
2. **Confirmation before cost.** Billable steps list the resources they create and an approximate cost, and run only
   after you type `yes`. Every deletion asks you to type `delete`.
3. **No silent runs.** `require_aws_confirmation` refuses when there is no terminal and no confirmation, so a script
   started from cron or CI cannot create resources by accident.
4. **No stored credentials.** Scripts use the standard AWS credential chain. `config` never stores keys, and the CI
   checks in Capstone 4 scan for secrets.
5. **Tagged and named.** Resources carry `Project=mla-academy` and `ManagedBy=aws-ml-course`, and names start with
   `MLA_RESOURCE_PREFIX` (default `mla-academy`), so you can find them in Tag Editor or Cost Explorer.
6. **Cleanup for everything.** `aws-ml-course lab cleanup <ID> --aws` (or `project cleanup`) runs the lab's AWS cleanup.
7. **Short-lived by default.** Endpoints are deleted after their smoke test unless you pass `--keep`. Schedules
   (EventBridge, Model Monitor) are disabled by default or created only by an explicit step that states the running cost.

## Before you run AWS steps

- Use a sandbox account or one with an AWS Budgets alert.
- Set `AWS_PROFILE` and `AWS_REGION` (or use `aws-ml-course config`). `aws-ml-course doctor` shows which identity
  the course will use.
- Some steps need `MLA_SAGEMAKER_ROLE_ARN` (a SageMaker execution role) and `MLA_BUCKET` (a bucket you own). Steps
  that need them say so and stop if they are missing.
- Terraform steps need Terraform 1.5 or newer.

## Known costs

The manifests' `creates` fields are the reference. Typical costs: training jobs on ml.m5.large are cents. A real-time
endpoint is about $0.115 an hour until deleted. A KMS key is about $1 a month. A Model Monitor hourly schedule is
about $22 a month. These are approximate us-east-1 on-demand prices; check the AWS pricing pages.

## Why the AWS steps train inside the container

A model pickled by your local scikit-learn (1.4 or newer) cannot be loaded by the SageMaker scikit-learn 1.2 serving
container. AWS deployment steps therefore train with `labkit.train_sklearn_in_container` (one short training job)
and serve the artefact that job produced. This is the same "train where you serve" rule that applies in production.
