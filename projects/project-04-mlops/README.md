# P4 · MLOps - automated retraining, model registry, Step Functions and EventBridge, CI/CD and prompt regression

Capstone 4 automates what Capstones 1 to 3 did by hand. A monthly pipeline checks the new data, retrains on a rolling window, evaluates the challenger against the approved champion on the same holdout, and registers a version that a named person must approve. Approval events drive a release with CI checks, a staging deployment, smoke tests and a second human gate for production. EventBridge and Step Functions start and watch the pipeline when data lands. Failure drills (data drift, a label bug, a renamed column) show each guardrail doing its job, and a (C02) prompt regression suite applies the same discipline to a GenAI prompt. The [Advanced] steps deploy the stack with Terraform and run the real SageMaker Pipeline from an S3 upload.

## Architecture

```mermaid
flowchart LR
  S3[(S3 data/monthly/)] -- Object Created --> EB1{{EventBridge\nnew-data rule}}
  CRON{{Monthly schedule}} --> SFN
  EB1 --> SFN[Step Functions\nstart + poll pipeline]
  SFN --> PL[SageMaker Pipeline\nPreprocess > Train > Evaluate > Condition]
  PL -->|PR-AUC ok| REG[(Model Registry\nPendingManualApproval)]
  PL -->|below floor| FAIL[Fail + SNS]
  REG -- reviewer approves --> EB2{{EventBridge\nmodel-approved rule}}
  EB2 --> CICD[Release: CI checks > staging >\nsmoke test > approval > prod]
  SFN --> SNS[SNS notifications]
  PR[Prompt regression suite] --> CICD
```

## Objectives

- Build a retraining pipeline (data quality, preprocessing, training, evaluation, condition, registration) with lineage
- Gate registration with champion/challenger evaluation on the same holdout, and stop on schema changes and label bugs
- Use a model registry with manual approval and approval events
- Orchestrate retraining with EventBridge rules and a Step Functions state machine that starts and polls a SageMaker Pipeline
- Run CI checks (unit tests, container-script tests, Terraform guardrails, secret scan) and a release with staging, smoke tests and a production approval gate
- (C02) Block a prompt change that regresses on format, PII or prompt injection with a prompt regression suite
- [Advanced] Deploy the stack with Terraform and run the real SageMaker Pipeline from an S3 upload

## Prerequisites

- Domain 3 lessons D3-L06 and D3-L07, labs D3-L06-LAB and D3-L07-LAB; Domain 4 lesson D4-L01 (drift)
- Capstone P3 (its inference.py is the serving code registered by the AWS pipeline)
- Optional AWS steps: Terraform >= 1.5, uv sync --extra sagemaker, MLA_SAGEMAKER_ROLE_ARN; MLA_BEDROCK_MODEL_ID for the Bedrock prompt run

## Packages

`scikit-learn`, `pandas`, `numpy`, `pyyaml`, `pytest`, `terraform (AWS steps)`, `sagemaker and boto3 (AWS steps)`

## AWS permissions (optional AWS steps only)

- Terraform: s3, sns, events, states, iam:CreateRole/PutRolePolicy/PassRole, sagemaker:CreateModelPackageGroup (and their Delete*)
- sagemaker:CreatePipeline, UpdatePipeline, DeletePipeline, ListModelPackages, DeleteModelPackage; iam:PassRole on the SageMaker role
- s3:PutObject on the P4 bucket; states:ListExecutions; bedrock:InvokeModel (prompt suite with --aws)

## Files

| File | Purpose |
|---|---|
| `src/features.py` | Monthly data generator with drift, label-bug and schema injections; schema check; feature transform; PSI |
| `src/pipeline.py` | Local pipeline: DataQuality > Preprocess > Train > Evaluate > Condition (floor + champion/challenger) > Register, with lineage |
| `src/registry.py` | Model package group with versions, approve/reject by a named reviewer, and EventBridge-shaped state-change events |
| `src/orchestration.py` | State machine static checks, a small ASL interpreter with mocked SageMaker/SNS, and an EventBridge pattern matcher |
| `src/prompt_regression.py` | (C02) Current vs candidate prompt over 6 cases: JSON, decision, PII, injection, length, cost; release gate; --aws uses Bedrock Converse |
| `src/ci_checks.py` | CI stage: compile, unit tests, state machine and events, Terraform guardrails, secret scan, release prompt |
| `src/cicd.py` | Release pipeline driven by approval events: Build, DeployStaging, SmokeTest, ManualApproval, DeployProd; --rollback |
| `src/container/preprocess.py, evaluate.py` | Processing scripts for the SageMaker Pipeline (Python 3.8, sklearn 1.2) |
| `src/sagemaker_pipeline_aws.py` | The real pipeline with the SageMaker SDK v2: ProcessingStep, TrainingStep, PropertyFile, ConditionStep, ModelStep, FailStep |
| `src/deploy_aws.py, upload_month_aws.py, destroy_aws.py` | [AWS] Terraform apply + pipeline upsert; upload a month (starts a billable run); delete everything |
| `statemachine/retraining.asl.json` | Choice on the event shape, startPipelineExecution, a Wait/Describe polling loop, SNS on success or failure |
| `events/*.json, events/samples/*.json` | EventBridge patterns (new data, model approved), the monthly schedule, and sample events |
| `prompts/` | Prompt templates, cases.yaml and release.json (current, candidate, gate thresholds) |
| `terraform/main.tf` | S3 (versioned, KMS, private, EventBridge on), SNS, model package group, state machine, rules, least-privilege roles |
| `tests/` | Unit tests for features, schema check and PSI; a test that chains the container scripts locally |
| `ci/github-actions.yml, ci/buildspec.yml` | Example CI definitions (inactive; copy into your own repository) |
| `validate.py` | 19 checks across the pipeline, registry, orchestration, prompt gate, CI and release |

## Configuration

Pipeline thresholds (`MIN_PR_AUC`, `TOLERANCE`, `PSI_ALERT`, `WINDOW_MONTHS`) and model parameters are at the top of src/pipeline.py. Prompt gate thresholds are in prompts/release.json. Terraform variables: `region`, `prefix`, `notification_email` (MLA_NOTIFY_EMAIL) and `enable_schedule` (off by default, because every scheduled run is billable).

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Pipeline run for month 1 - registers v1 (PendingManualApproval) | `python src/pipeline.py --month 1` | local |
| 2 | A named reviewer approves v1 (emits the approval event) | `python src/registry.py approve 1 --reviewer risk-team` | local |
| 3 | Orchestration - validate the state machine, simulate 5 executions, route events through EventBridge rules | `python src/orchestration.py` | local |
| 4 | (C02) Prompt regression suite - current vs candidate prompt, with a release gate | `python src/prompt_regression.py` | local |
| 5 | Release v1 - CI checks, staging, smoke test, stop at the production gate | `python src/ci_checks.py && python src/cicd.py` | local |
| 6 | Approve production for v1 and deploy | `python src/cicd.py --approve-prod head-of-risk` | local |
| 7 | Month 2 - challenger vs champion, register v2, approve and release it to production | `python src/pipeline.py --month 2 && python src/registry.py approve 2 --reviewer risk-team && python src/cicd.py --approve-prod head-of-risk` | local |
| 8 | Month 3 with data drift, then failure drills (label bug, schema change) | `python src/pipeline.py --month 3 --inject drift && python src/pipeline.py --month 4 --inject label_bug --expect-fail && python src/pipeline.py --month 4 --inject schema --expect-fail` | local |
| 9 | [Advanced] Terraform stack (S3, EventBridge, Step Functions, SNS, model package group) + SageMaker Pipeline definition | `python src/deploy_aws.py` | AWS |
| 10 | [Advanced] Upload month 5 - EventBridge starts Step Functions, which runs the SageMaker Pipeline | `python src/upload_month_aws.py --month 5` | AWS, billable |

## Run it

```bash
aws-ml-course project P4                 # overview
aws-ml-course project run P4             # local steps
aws-ml-course project run P4 --step 2    # one step
aws-ml-course project validate P4
aws-ml-course project run P4 --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

1. **Lineage first.** Every execution records a data hash, a code hash, the git commit and its execution id, and the registry copies them into the version. If you cannot say what data and code produced a model, you cannot approve it.
2. **Champion/challenger on the same holdout.** In month 2 the challenger (0.47) is compared with v1 re-scored on month 2's holdout (0.43), not with v1's month-1 score. Comparing two numbers from different test sets is the commonest mistake here.
3. **Drift is a reason to retrain, not to stop.** In month 3 PSI flags four features. The pipeline keeps going because retraining on the new data is the fix, and the challenger beats the champion on drifted data. v3 is left pending: decide whether you would approve it, and what you would check first.
4. **Drills.** Shuffled labels still train a model, but the floor stops it at Condition. A renamed column stops at DataQuality before any compute is spent.
5. **Two humans.** A reviewer approves the model; someone else approves production. CI runs on every release, and production keeps the previous version so `python src/cicd.py --rollback prod` is instant.
6. **Orchestration.** The state machine branches on the event shape, polls the pipeline with Wait and Describe (Step Functions has no .sync integration for pipeline executions), retries throttling, and always notifies. The simulator runs five scenarios, including SageMaker being down.
7. **Prompts are code.** The friendlier v2 prompt dropped two lines. The suite shows it leaks card numbers and emails, obeys an injected instruction, and breaks the JSON contract, so the gate blocks it.

## Expected output

Month 1: v1 registered (PR-AUC ~0.26). Month 2: challenger ~0.47 beats champion v1 ~0.43 on the same holdout; v2 released.
Month 3 (drift): PSI alerts on log_amount, distance_km, far_from_home, merchant_online; challenger beats the champion and is registered as v3 (left pending for you).
Drills: label bug fails at Condition (PR-AUC ~0.02); renamed column fails at DataQuality.
Orchestration: state machine valid; 5/5 simulated executions as expected; only Approved events reach CI/CD.
Prompt regression: v1 passes 6/6; v2 is BLOCKED (PII leaks, injection followed, not JSON).
CI: 6/6 checks; production goes v1 -> v2 with v1 kept for rollback.

## Validation

`aws-ml-course project validate P4` runs `python validate.py`, which checks:

- 5+ executions, months 1 and 2 registered, drift alert raised and retrained, label bug stopped at Condition, schema change stopped at DataQuality
- challengers compared with the champion on the same holdout; every version has lineage; 2+ versions approved by a named reviewer
- state machine valid and 5 simulated executions behave; EventBridge rules match only what they should
- the release prompt passes and the regressed candidate is blocked; all CI checks pass
- a release waited at the production gate; production was upgraded with the previous version kept for rollback

## Exercises

1. Approve or reject v3 with a reason. What evidence from executions.jsonl would you attach to the decision?
2. Write prompt v3 that keeps v2's warmer tone but passes the gate. Point prompts/release.json at it and rerun step 4.
3. Make the state machine also stop the pipeline (StopPipelineExecution) if it is still Executing after 3 hours, and add a simulation for it.
4. Add a CI check that fails when any Terraform IAM statement uses Resource = "*" without a condition.

## Troubleshooting

| Problem | Fix |
|---|---|
| Step 7 says 'challenger worse than champion' | Results depend on the data window; rerun from scratch with `aws-ml-course project cleanup P4` then `project run P4`. The validator checks behaviour, not exact numbers. |
| `version N is already Approved` | Approvals are one-way. Clean up and rerun, or register a new version with another pipeline run. |
| `terraform fmt skipped` in CI | Install Terraform to include the formatting check; the static guardrails run either way. |
| `ModelPackageGroup ... cannot be deleted` | destroy_aws.py deletes every model package first. If you registered versions elsewhere in the group, delete them too. |
| Nothing happens after upload_month_aws.py | The bucket needs EventBridge notifications (Terraform enables them) and the key must start with data/monthly/ and be over 1 KB. |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course project run P4 --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course project cleanup P4         # local: python -m aws_ml_course.labkit clean terraform/.terraform terraform/terraform.tfstate terraform/terraform.tfstate.backup terraform/.terraform.lock.hcl
aws-ml-course project cleanup P4 --aws   # AWS: deletes what the AWS steps created (type 'delete')
```

**Cost:** Steps 1 to 8 are free and local. Step 9 creates resources that cost about $0 while idle. Step 10 runs two Processing jobs and one Training job on ml.m5.large (about $0.05). Running `prompt_regression.py --aws` makes 12 Bedrock requests (a few cents). Run `python src/destroy_aws.py` to remove everything, including the bucket and its data.
