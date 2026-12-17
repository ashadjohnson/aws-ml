# D3-L07-LAB · Orchestrate retraining with Step Functions and EventBridge (validate, simulate, match events, deploy)

Step Functions is the general-purpose orchestrator on the exam: it calls Lambda, Glue, SageMaker and SNS directly (`.sync` waits for jobs), handles retries and errors declaratively, and pairs with EventBridge so new data or a model approval starts a workflow. This lab works on a real retraining definition (`statemachine/retrain.asl.json`) entirely offline: a static validator, a local interpreter with mocked task results, and an EventBridge pattern matcher. The [Advanced] AWS steps deploy the same definition with Terraform and trigger it with a real upload that stops before any billable training.

## Objectives

- Statically validate an Amazon States Language definition (reachability, Choice defaults, Retry/Catch, timeouts)
- Simulate executions locally, including Retry with exponential backoff and Catch into a notification path
- Use ResultPath to keep the original input and the error together
- Write and test EventBridge event patterns with prefix, suffix, numeric and anything-but matching
- [Advanced] Deploy S3 -> EventBridge -> Step Functions with Terraform and trigger it with a real upload

## Prerequisites

- Lesson D3-L07 (and D3-L06)
- Optional AWS steps: Terraform >= 1.5 and AWS credentials

## Packages

`none beyond the course; terraform (optional)`

## AWS permissions (optional AWS steps only)

- s3:CreateBucket, s3:PutBucketNotification, s3:PutObject, s3:DeleteBucket and related bucket configuration
- lambda:CreateFunction, lambda:DeleteFunction; sns:CreateTopic, sns:DeleteTopic
- states:CreateStateMachine, states:DeleteStateMachine, states:ListExecutions, states:DescribeExecution, states:GetExecutionHistory
- events:PutRule, events:PutTargets, events:DeleteRule, events:RemoveTargets
- iam:CreateRole, iam:PutRolePolicy, iam:PassRole, iam:DeleteRole, iam:DeleteRolePolicy

## Files

| File | Purpose |
|---|---|
| `statemachine/retrain.asl.json` | Retraining workflow: Lambda validate -> Choice -> SageMaker training (.sync) -> Succeed, with Retry/Catch -> SNS -> Fail |
| `statemachine/broken.asl.json` | A definition with 8 planted problems for the validator to find |
| `src/asl.py` | Loads an ASL template and fills ${placeholders} (Terraform uses templatefile() for the same file) |
| `src/asl_validate.py` | Static checks: reachability, missing targets, Choice Default, Retry/Catch/TimeoutSeconds on .sync tasks |
| `src/simulate.py` | Local interpreter: Parameters, ResultSelector, ResultPath, Choice rules, Retry with backoff, Catch |
| `src/event_patterns.py` | EventBridge pattern matcher (prefix, suffix, numeric, anything-but, exists) tested on events/ x rules/ |
| `rules/*.json, events/*.json` | Four rules and eight sample events (S3 Object Created, model package approved/rejected, training job state changes) |
| `terraform/main.tf, terraform/lambda/validate.py` | [Advanced] S3 bucket with EventBridge notifications, rule with input transformer, Lambda, SNS, state machine, IAM roles |
| `src/deploy_aws.py, src/trigger_aws.py, src/destroy_aws.py` | [AWS] apply, upload a 10-row file and read the execution history, destroy |
| `validate.py` | Checks validator findings, simulated outcomes and pattern matches |

## Configuration

AWS steps use `AWS_REGION` (default us-east-1) and `MLA_RESOURCE_PREFIX`. The Terraform variable `training_image` defaults to the us-east-1 XGBoost image; set it for other regions (`-var training_image=...`) if you ever run training through this workflow.

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Validate the retraining state machine | `python src/asl_validate.py statemachine/retrain.asl.json` | local |
| 2 | Run the validator on a deliberately broken definition | `python src/asl_validate.py statemachine/broken.asl.json --expect-problems` | local |
| 3 | Simulate five executions with mocked task results (retry, catch, choice) | `python src/simulate.py` | local |
| 4 | Test EventBridge rules against sample events | `python src/event_patterns.py` | local |
| 5 | [Advanced] Deploy S3, EventBridge rule, Lambda, SNS and the state machine with Terraform | `python src/deploy_aws.py` | AWS |
| 6 | Upload a 10-row file and watch the workflow stop at validation (no training job) | `python src/trigger_aws.py` | AWS |

## Run it

```bash
aws-ml-course lab D3-L07-LAB                 # overview
aws-ml-course lab run D3-L07-LAB             # local steps
aws-ml-course lab run D3-L07-LAB --step 2    # one step
aws-ml-course lab validate D3-L07-LAB
aws-ml-course lab run D3-L07-LAB --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

1. **Validate before deploying.** `asl_validate.py` finds the problems the console would reject (missing states) and the ones it would accept but regret later: a Choice without `Default` fails the execution with `States.NoChoiceMatched`, a `.sync` training task without `Catch` fails silently, and a Standard workflow without `TimeoutSeconds` can run for up to a year.
2. **Simulate.** Five scenarios run with mocked results. `throttled-once` shows `Retry` (IntervalSeconds 30, BackoffRate 2) absorbing a transient error. `training-keeps-failing` exhausts `MaxAttempts: 2`, then `Catch` writes the error to `$.error` using `ResultPath` so the original input survives for the SNS message. Notice `NotifyFailure` uses `"ResultPath": null`: without it, the SNS response would replace the state data.
3. **Event patterns.** Values in a list are OR; fields are AND. `new-raw-data` uses `prefix: raw/` so writing model artifacts under `models/` cannot re-trigger retraining (an infinite loop), and `numeric > 0` skips empty `_SUCCESS` markers.
4. **[Advanced] AWS.** The Terraform module enables EventBridge notifications on the bucket and uses an input transformer to pass only `{bucket, key}` to the state machine. The trigger step uploads 10 rows, so `IsValid` routes to `NotifyFailure` and no training job runs.

Exam angles: Step Functions vs SageMaker Pipelines (general AWS orchestration vs ML-native lineage and caching); `.sync` vs `.waitForTaskToken` (human approval); Standard vs Express workflows; EventBridge vs S3 event notifications to Lambda.

## Expected output

retrain.asl.json: 6 states, 0 problems. broken.asl.json: 8 problems (Choice without Default, missing state, unreachable states, .sync task without Retry/Catch/TimeoutSeconds, no machine timeout).
Simulation: happy-path and throttled-once SUCCEEDED (one retry, 30 s backoff); too-few-rows, training-keeps-failing and lambda-bug FAILED via NotifyFailure.
Patterns: new-raw-data matches only s3-raw-csv; not-csv-uploads matches the _SUCCESS marker and the model artifact.

## Validation

`aws-ml-course lab validate D3-L07-LAB` runs `python validate.py`, which checks:

- retrain.asl.json has no structural problems
- The validator reports a missing Choice Default, a missing state, unreachable states and a .sync task without Catch in broken.asl.json
- Every simulated scenario ends with the expected status
- A transient throttle is retried once and succeeds
- Exhausted retries are caught and the error is kept at $.error
- Every rule matches exactly the expected sample events

## Exercises

1. Remove `"ResultPath": null` from NotifyFailure and rerun step 3. What happens to the output of the failed scenarios?
2. Add a `Wait` + `HumanApproval` state that uses `arn:aws:states:::sqs:sendMessage.waitForTaskToken` before `Done`, then rerun the validator.
3. Write a rule that matches training jobs that ran longer than 1 hour, using a numeric matcher on a field you add to the training events.
4. Change `MaxAttempts` on Train to 4 and predict the total backoff wait before running step 3.

## Troubleshooting

| Problem | Fix |
|---|---|
| `unfilled placeholders` from asl.py | You added a `${name}` to the definition; add it to `LOCAL_VALUES` in src/asl.py and to `templatefile()` in terraform/main.tf |
| A scenario ends differently than expected | Read its path column: it shows each state, retry and catch in order |
| `Terraform is not installed` | Install Terraform 1.5+ (only needed for the [Advanced] AWS steps) |
| No execution starts after the upload | Check `aws s3api get-bucket-notification-configuration` shows EventBridge enabled, then `aws events test-event-pattern` with the rule and an event |
| Execution fails with `States.TaskFailed` on ValidateData | Read the Lambda's CloudWatch logs; the role needs s3:GetObject on raw/* |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D3-L07-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D3-L07-LAB         # local: python -m aws_ml_course.labkit clean terraform/.terraform terraform/.build terraform/terraform.tfstate terraform/terraform.tfstate.backup terraform/.terraform.lock.hcl
aws-ml-course lab cleanup D3-L07-LAB --aws   # AWS: deletes what the AWS steps created (type 'delete')
```

**Cost:** Local steps are free. Idle resources (bucket, rule, state machine, Lambda, SNS topic, roles) cost nothing; one Standard execution with a few state transitions and one Lambda invocation are within the free tier. A valid file with 1000+ rows WOULD start an ml.m5.xlarge training job, so only upload the 10-row file this lab creates. Run the AWS cleanup when done.
