# D3-L07 · Orchestrating with AWS Step Functions, Amazon EventBridge, and AWS Lambda

> **Domain 3 · Task 3.3 Automate and orchestrate ML workflows (CI/CD)** · ~60 minutes · Related: `D3-L07-LAB`, Project P4
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

Not every ML workflow is a pure SageMaker DAG. Real systems react to events
("a new file arrived", "a model was approved", "drift was detected"),
call many services (Glue, Athena, SageMaker, Lambda, SNS, DynamoDB), wait
for humans, and need precise error handling. **AWS Step Functions** is a
serverless state-machine service for that orchestration. **Amazon
EventBridge** routes events and runs schedules. **AWS Lambda** runs small
pieces of glue code. This lesson teaches the Amazon States Language (ASL),
service integrations, error handling, human approval, and event-driven
patterns for ML.

## 2. Learning objectives

1. Write an ASL state machine with Task, Choice, Parallel, Map, Wait, Pass,
   Succeed and Fail states.
2. Use the `.sync` and `.waitForTaskToken` integration patterns with
   SageMaker, Glue and Lambda.
3. Add `Retry` and `Catch` blocks and send failures to SNS.
4. Write EventBridge event patterns and schedules that start workflows
   (S3 object created, model approved, Model Monitor violation).
5. Choose between Step Functions Standard and Express workflows, and between
   Step Functions, SageMaker Pipelines and MWAA.

## 3. Technical foundations

**State types.**

| State | Use |
|---|---|
| `Task` | Call a service (SageMaker CreateTrainingJob, Glue StartJobRun, Lambda Invoke, Athena StartQueryExecution, SNS Publish, Bedrock InvokeModel) |
| `Choice` | Branch on input values (`NumericGreaterThanEquals`, `StringEquals`, …) |
| `Parallel` | Run branches concurrently, wait for all |
| `Map` | Iterate over items; Distributed Map processes millions of S3 objects |
| `Wait` | Pause for seconds or until a timestamp |
| `Pass`, `Succeed`, `Fail` | Shape data or finish |

**Integration patterns.**

- **Request/Response** (default): call the API and move on immediately.
- **Run a job `.sync`**: e.g. `arn:aws:states:::sagemaker:createTrainingJob.sync`
  waits until the training job finishes, polling for you.
- **Wait for callback `.waitForTaskToken`**: pass a task token to an external
  system (a human approval email, a Lambda, an SQS consumer) and pause until
  it calls `SendTaskSuccess` / `SendTaskFailure`. Standard workflows can wait
  up to one year.

**Standard vs Express.** Standard: exactly-once, up to one year, full
execution history, priced per state transition – right for ML training
workflows. Express: at-least-once, up to five minutes, very high volume,
priced per duration – right for high-rate event processing, not long jobs.

**EventBridge.** Events from AWS services (SageMaker job state changes,
model package state change, S3 object created when EventBridge
notifications are enabled on the bucket, CloudWatch alarm state change)
land on the default event bus. **Rules** match events with JSON patterns and
send them to targets (Step Functions, Lambda, SQS, SNS, CodePipeline,
SageMaker Pipelines). **EventBridge Scheduler** runs cron/rate schedules.

## 4. Detailed explanations

### Error handling

```json
"Retry": [{"ErrorEquals": ["SageMaker.AmazonSageMakerException", "ThrottlingException"],
           "IntervalSeconds": 30, "MaxAttempts": 3, "BackoffRate": 2.0}],
"Catch": [{"ErrorEquals": ["States.ALL"], "ResultPath": "$.error", "Next": "NotifyFailure"}]
```

Retry transient errors with backoff; catch everything else, keep the error
in `ResultPath` so the original input is preserved, and route to a
notification state. Set `TimeoutSeconds` on tasks and `HeartbeatSeconds` on
callbacks so executions do not hang forever.

### Data flow

`InputPath` selects part of the input, `Parameters` builds the API request
(keys ending in `.$` are JSONPath), `ResultSelector` reshapes the result,
`ResultPath` decides where to put it, `OutputPath` filters what moves on.
Newer state machines can use JSONata with `Arguments`/`Output` instead;
both are valid.

### Human approval

A `Task` with `.waitForTaskToken` invokes a Lambda that emails an approver a
link to an API Gateway endpoint carrying the token. When the approver
clicks Approve, the endpoint calls `SendTaskSuccess` and the workflow
continues to deployment.

### Event-driven ML patterns

| Event | Rule target | Purpose |
|---|---|---|
| S3 `Object Created` in `raw/` | Step Functions | Validate → Glue job → start SageMaker Pipeline |
| `SageMaker Model Package State Change` = Approved | CodePipeline or Step Functions | Deploy |
| CloudWatch alarm on Model Monitor violations | Step Functions | Retraining workflow (D4-L02) |
| `SageMaker Training Job State Change` = Failed | SNS / Lambda | Notify, open ticket |
| Schedule `cron(0 3 ? * MON *)` | SageMaker Pipeline | Weekly retraining |

EventBridge can start a SageMaker Pipeline directly as a target, with
pipeline parameters mapped from the event.

### Choosing the orchestrator

- **SageMaker Pipelines**: ML steps, lineage, caching, registry.
- **Step Functions**: cross-service workflows, human approvals, complex
  error handling, Distributed Map, can call SageMaker Pipelines as a step.
- **Amazon MWAA**: teams with Airflow DAGs and Python operators.
- **Lambda alone**: one short action (< 15 minutes), no state.

## 5. AWS service architecture

New data arrives in S3 and EventBridge starts a Standard state machine. A
Lambda validates the schema. A Glue job transforms the data (`.sync`). A
SageMaker training job runs (`.sync`), then a Lambda evaluates metrics. A
`Choice` state either requests human approval (callback) and deploys, or
notifies SNS. Every execution is visible in the Step Functions console with
input/output per state; logs go to CloudWatch Logs and traces to X-Ray.

## 6. Python implementation

Define and inspect a state machine from Python. The local helper validates
structure before anything is deployed:

```python
import json

definition = {
  "Comment": "Retrain on new data",
  "StartAt": "ValidateData",
  "States": {
    "ValidateData": {"Type": "Task", "Resource": "arn:aws:states:::lambda:invoke",
      "Parameters": {"FunctionName": "mla-validate", "Payload.$": "$"},
      "ResultSelector": {"valid.$": "$.Payload.valid"}, "ResultPath": "$.validation",
      "Next": "IsValid"},
    "IsValid": {"Type": "Choice",
      "Choices": [{"Variable": "$.validation.valid", "BooleanEquals": True, "Next": "Train"}],
      "Default": "NotifyFailure"},
    "Train": {"Type": "Task", "Resource": "arn:aws:states:::sagemaker:createTrainingJob.sync",
      "Parameters": {"TrainingJobName.$": "States.Format('churn-{}', $$.Execution.Name)",
                     "AlgorithmSpecification": {"TrainingImage": "<xgboost-image>", "TrainingInputMode": "File"},
                     "RoleArn": "<role>", "OutputDataConfig": {"S3OutputPath": "s3://<bucket>/models/"},
                     "ResourceConfig": {"InstanceType": "ml.m5.xlarge", "InstanceCount": 1, "VolumeSizeInGB": 10},
                     "StoppingCondition": {"MaxRuntimeInSeconds": 3600}},
      "Retry": [{"ErrorEquals": ["SageMaker.AmazonSageMakerException"], "MaxAttempts": 2, "BackoffRate": 2}],
      "Catch": [{"ErrorEquals": ["States.ALL"], "ResultPath": "$.error", "Next": "NotifyFailure"}],
      "Next": "Done"},
    "NotifyFailure": {"Type": "Task", "Resource": "arn:aws:states:::sns:publish",
      "Parameters": {"TopicArn": "<topic>", "Message.$": "States.JsonToString($)"}, "Next": "Failed"},
    "Failed": {"Type": "Fail", "Error": "RetrainFailed"},
    "Done": {"Type": "Succeed"}}}

def reachable(defn):
    seen, todo = set(), [defn["StartAt"]]
    while todo:
        s = todo.pop()
        if s in seen: continue
        seen.add(s); st = defn["States"][s]
        nxt = [st.get("Next"), st.get("Default")] + [c["Next"] for c in st.get("Choices", [])] \
              + [c["Next"] for c in st.get("Catch", [])]
        todo += [n for n in nxt if n]
    return seen

assert reachable(definition) == set(definition["States"]), "unreachable states"
print(json.dumps(definition)[:120])
```

A simple EventBridge pattern matcher (the lab implements a fuller one):

```python
def matches(pattern, event):
    for key, expected in pattern.items():
        if key not in event: return False
        if isinstance(expected, dict):
            if not isinstance(event[key], dict) or not matches(expected, event[key]): return False
        elif event[key] not in expected:
            return False
    return True
```

## 7. AWS CLI implementation

```bash
aws stepfunctions validate-state-machine-definition --definition file://retrain.asl.json
aws stepfunctions create-state-machine --name mla-retrain --type STANDARD \
  --definition file://retrain.asl.json --role-arn <states-role>
aws stepfunctions start-execution --state-machine-arn <arn> --input '{"key":"raw/2026-12-01.csv"}'
aws stepfunctions get-execution-history --execution-arn <exec-arn> --max-items 20

aws events put-rule --name mla-new-data --event-pattern '{
  "source":["aws.s3"],"detail-type":["Object Created"],
  "detail":{"bucket":{"name":["<bucket>"]},"object":{"key":[{"prefix":"raw/"}]}}}'
aws events put-targets --rule mla-new-data --targets Id=sfn,Arn=<arn>,RoleArn=<events-role>
aws scheduler create-schedule --name mla-weekly --schedule-expression 'cron(0 3 ? * MON *)' \
  --flexible-time-window Mode=OFF --target Arn=<arn>,RoleArn=<scheduler-role>
```

## 8. Architecture diagram

```mermaid
flowchart LR
  S3[(S3 raw/)] -- Object Created --> EB[EventBridge rule]
  EB --> SF[Step Functions Standard]
  SF --> V[Lambda: validate]
  V --> G[Glue job .sync]
  G --> T[SageMaker training .sync]
  T --> E[Lambda: evaluate]
  E --> C{metric ok?}
  C -- yes --> H[Human approval\n.waitForTaskToken]
  H --> D[Deploy endpoint]
  C -- no --> N[SNS notify]
```

## 9. Practical engineering scenario

A fraud team receives partner files at unpredictable times. A cron job
processed whatever was present at 02:00, so late files waited a day and
failures were silent. The engineer enables EventBridge notifications on the
bucket, adds a rule for `Object Created` under `incoming/`, and starts a
Step Functions Standard workflow: validate schema (Lambda), transform (Glue
`.sync`), score with batch transform (`.sync`), write results, and publish
to SNS. Retries handle throttling, and `Catch` sends failures to an on-call
topic with the execution link. Files are processed within minutes of
arrival and every failure has a visible execution history.

## 10. Hands-on lab

`aws-ml-course lab D3-L07-LAB`:

1. Loads `statemachine/retrain.asl.json` and runs a static validator
   (reachable states, terminal states, Retry/Catch on every SageMaker task,
   timeouts set).
2. Simulates an execution locally with mocked task results, including a
   failure path that hits `Catch`.
3. Tests an EventBridge pattern matcher against sample events (S3 Object
   Created, model approved, training failed) – including prefix matching.
4. [Advanced] Validates the Terraform module if Terraform is installed. The
   AWS step that applies it asks for confirmation; cleanup destroys it.

## 11. Common mistakes

- Using Express workflows for training that runs longer than five minutes.
- Polling job status in a Lambda loop instead of using `.sync`.
- `Catch` without `ResultPath`, which replaces the input with the error and
  loses context.
- No `TimeoutSeconds`/`HeartbeatSeconds` on callback tasks.
- Forgetting to enable EventBridge notifications on the S3 bucket, so the
  rule never fires.
- Lambda functions doing long-running work beyond the 15-minute limit.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Rule never triggers | Pattern mismatch or bucket notifications to EventBridge disabled | Compare a real event (use an archive or a catch-all rule to CloudWatch Logs); enable notifications |
| `States.Runtime` error | JSONPath refers to a missing field | Inspect the state input in execution history; fix `Parameters`/`ResultPath` |
| `AccessDeniedException` calling SageMaker | State machine role lacks `sagemaker:CreateTrainingJob`, `iam:PassRole`, or events permissions for `.sync` | Add the permissions, including `events:PutRule`/`PutTargets` on the managed rule |
| Execution waits forever | Callback token never returned | Add `HeartbeatSeconds`; check the approver flow |
| Duplicate processing | Express workflow at-least-once or duplicate events | Make tasks idempotent (job name from object key/etag) |

## 13. Certification examination questions

**Q1.** A workflow must run a Glue job, then a SageMaker training job, then
wait for a manager's approval (which can take days) before deploying. Which
service fits BEST?

A. A single Lambda function
B. AWS Step Functions Standard workflow with `.sync` tasks and a `.waitForTaskToken` approval step
C. Step Functions Express workflow
D. Amazon SQS

<details><summary>Answer</summary>

**B.** Standard workflows support long waits, `.sync` job integrations and
callback tokens for human approval. Express is limited to five minutes;
Lambda to 15 minutes.
</details>

**Q2.** A team wants to start a retraining workflow whenever a new object is
written under the `raw/` prefix of a bucket, with the LEAST custom code.
What should they do?

A. Write a Lambda that lists the bucket every minute
B. Enable EventBridge notifications on the bucket and create a rule for `Object Created` with a prefix filter targeting the workflow
C. Use S3 Inventory reports
D. Use CloudTrail Lake queries

<details><summary>Answer</summary>

**B.** EventBridge rules with prefix matching start targets directly.
</details>

**Q3.** A Step Functions task that calls SageMaker sometimes fails with a
throttling error. What is the BEST way to make it resilient?

A. Add a `Retry` with exponential backoff for the throttling error
B. Add a `Wait` state of 10 minutes before every task
C. Switch to an Express workflow
D. Increase the Lambda memory

<details><summary>Answer</summary>

**A.** `Retry` with `BackoffRate` handles transient errors declaratively.
</details>

## 14. Knowledge assessment

1. What is the difference between `.sync` and `.waitForTaskToken`?
2. When would you choose an Express workflow?
3. Why set `ResultPath` in a `Catch`?

<details><summary>Model answers</summary>

1. `.sync` waits for an AWS job to complete (the service polls for you);
   `.waitForTaskToken` pauses until an external party returns the token.
2. High-volume, short (< 5 min) event processing where at-least-once is
   acceptable and cost per execution matters.
3. To keep the original input and add the error information, so downstream
   states (notifications) have full context.
</details>

Interactive: `aws-ml-course quiz D3-L07`.

## 15. Key takeaways

- Step Functions orchestrates cross-service ML workflows with ASL.
- `.sync` for jobs, `.waitForTaskToken` for humans/external systems.
- `Retry` + `Catch` + timeouts make workflows reliable.
- EventBridge rules and schedules make ML workflows event-driven.
- Standard for long ML flows; Express for short high-volume events.

## 16. Official documentation and references

- Step Functions developer guide: https://docs.aws.amazon.com/step-functions/latest/dg/welcome.html
- Service integration patterns: https://docs.aws.amazon.com/step-functions/latest/dg/connect-to-resource.html
- SageMaker integration: https://docs.aws.amazon.com/step-functions/latest/dg/connect-sagemaker.html
- Error handling: https://docs.aws.amazon.com/step-functions/latest/dg/concepts-error-handling.html
- Standard vs Express: https://docs.aws.amazon.com/step-functions/latest/dg/concepts-standard-vs-express.html
- EventBridge event patterns: https://docs.aws.amazon.com/eventbridge/latest/userguide/eb-event-patterns.html
- S3 events to EventBridge: https://docs.aws.amazon.com/AmazonS3/latest/userguide/EventBridge.html
- EventBridge Scheduler: https://docs.aws.amazon.com/scheduler/latest/UserGuide/what-is-scheduler.html
