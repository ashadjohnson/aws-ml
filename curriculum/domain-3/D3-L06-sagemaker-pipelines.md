# D3-L06 · SageMaker Pipelines and Model Approval Workflows

> **Domain 3 · Task 3.3 Automate and orchestrate ML workflows (CI/CD)** · ~75 minutes · Related: `D3-L06-LAB`, Project P4
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

A notebook that prepares data, trains, evaluates and registers a model is
not a production process: nobody can rerun it reliably, audit it or trigger
it automatically. **Amazon SageMaker Pipelines** turns those steps into a
directed acyclic graph (DAG) of managed jobs with parameters, caching,
conditions and lineage. Combined with the **SageMaker Model Registry**, it
gives a controlled path from data to an approved, versioned model package
that deployment automation can pick up. This lesson covers pipeline step
types, parameters, property references, conditions, caching, failure
handling, the registry's approval states and how approval triggers
deployment.

## 2. Learning objectives

1. Describe the main SageMaker Pipelines step types and when to use each.
2. Build a pipeline with parameters, data dependencies (properties),
   a quality-gate `ConditionStep`, and `RegisterModel`/`ModelStep`.
3. Use step caching, retry policies and `FailStep` correctly.
4. Explain model package groups, versions and approval statuses
   (`PendingManualApproval`, `Approved`, `Rejected`) and how an EventBridge
   rule on approval triggers deployment.
5. Compare SageMaker Pipelines with Step Functions, MWAA (Apache Airflow)
   and SageMaker Projects.

## 3. Technical foundations

A pipeline definition is JSON that the SageMaker Python SDK generates from
Python objects. Each step runs as a managed SageMaker job (or a lightweight
action), and SageMaker infers the DAG from **data dependencies**: when step
B uses `step_a.properties.ProcessingOutputConfig.Outputs["train"].S3Output.S3Uri`,
B runs after A. You can also add explicit `depends_on`.

| Step type | Purpose |
|---|---|
| `ProcessingStep` | Data preparation, feature engineering, evaluation (SKLearnProcessor, ScriptProcessor, Spark) |
| `TrainingStep` | A SageMaker training job |
| `TuningStep` | Automatic model tuning (HPO) |
| `ModelStep` | Create a model or register a model package |
| `TransformStep` | Batch transform |
| `ConditionStep` | Branch on a condition (for example AUC ≥ threshold) |
| `FailStep` | Stop the execution with a failed status and message |
| `LambdaStep` | Run a Lambda function (small custom logic) |
| `CallbackStep` | Wait for an external system via SQS token |
| `QualityCheckStep` / `ClarifyCheckStep` | Compute data/model quality or bias baselines and check drift against them |
| `EMRStep`, `NotebookJobStep` | Run EMR steps or notebooks |

The `@step` decorator lets you turn a Python function into a pipeline step
without writing a separate script.

**Parameters** (`ParameterString`, `ParameterInteger`, `ParameterFloat`,
`ParameterBoolean`) are set per execution: input data URI, instance type,
approval status, metric threshold.

**PropertyFile + JsonGet** read values from a JSON file written by a
processing step (for example `evaluation.json`) so a `ConditionStep` can
compare metrics.

## 4. Detailed explanations

### The canonical training pipeline

1. **Process**: split and transform raw data; output train/validation/test.
2. **Train**: training job on the processed data.
3. **Evaluate**: processing job loads the model artifact, scores the test set,
   writes `evaluation.json`.
4. **Condition**: if `auc >= threshold` then register, else `FailStep`.
5. **Register**: create a model package version in a model package group
   with metrics, inference image, approval status `PendingManualApproval`.

Optional steps: `ClarifyCheckStep` for bias, `QualityCheckStep` to create a
Model Monitor baseline, `TransformStep` for batch scoring.

### Caching

Enable `CacheConfig(enable_caching=True, expire_after="P30D")` on expensive
steps. If the step's arguments are identical to a previous successful run,
SageMaker reuses the output instead of running again. Caching is keyed on
the step's inputs and configuration, so it is safe for deterministic
steps. Disable it when a step reads from a location whose contents change
under the same URI.

### Retries and failure

`RetryPolicy` handles transient errors (`SageMaker.JOB_INTERNAL_ERROR`,
`SageMaker.CAPACITY_ERROR`, throttling) with exponential backoff. A failed
step fails the execution; you can `retry-pipeline-execution` after fixing
the cause, and successful steps are not rerun if cached. Use `FailStep` for
business failures ("model below threshold") so the reason is visible.

### Model Registry

- **Model package group**: one per use case (for example `churn-model`).
- **Model package (version)**: immutable record of image URI, model data URL,
  metrics, data lineage, approval status and optional model card.
- **Approval status**: `PendingManualApproval` → `Approved` or `Rejected`.
  Approval can be done in Studio, via `update-model-package`, or by an
  automated policy.
- Changing status emits an EventBridge event
  (`SageMaker Model Package State Change`). A rule on
  `ModelApprovalStatus = Approved` starts the deployment pipeline
  (CodePipeline or Step Functions). This separates **training** (data
  scientists) from **deployment** (platform team) with a clear handoff.
- Cross-account: share the model package group via resource policy so a
  production account can deploy approved versions.

### Lineage and experiments

Pipelines automatically record lineage: which data, code, image and
parameters produced each artifact. SageMaker Experiments / managed MLflow
(D2-L06) record runs. Together they answer the auditor's question "which
data trained the model in production?".

### Choosing an orchestrator

| Need | Best fit |
|---|---|
| ML steps on SageMaker with lineage and registry | SageMaker Pipelines |
| Integrating many AWS services, human approval, long waits, branching on non-ML logic | AWS Step Functions (D3-L07) |
| Existing Airflow DAGs, cross-platform tasks | Amazon MWAA |
| Pre-built MLOps templates (repo + pipeline + deployment) | SageMaker Projects |
| Simple event reaction | EventBridge + Lambda |

## 5. AWS service architecture

Raw data lands in S3. An EventBridge schedule (or a new-data event) starts
the pipeline. Processing, training and evaluation run as SageMaker jobs in
private subnets with KMS-encrypted volumes. The registered model version
waits for approval. A reviewer approves in Studio; EventBridge triggers
CodePipeline, which deploys a CloudFormation endpoint stack to staging, runs
tests, then deploys to production with blue/green guardrails (D3-L08).

## 6. Python implementation

```python
# pipeline.py – SageMaker Python SDK v2 (pip install "sagemaker>=2.200")
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.parameters import ParameterString, ParameterFloat
from sagemaker.workflow.steps import ProcessingStep, TrainingStep, CacheConfig
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.inputs import TrainingInput
from sagemaker.estimator import Estimator
from sagemaker.model import Model
from sagemaker import image_uris

session = PipelineSession()
role = "arn:aws:iam::<account>:role/mla-sagemaker-exec"
input_uri = ParameterString("InputData", default_value="s3://<bucket>/raw/churn.csv")
auc_min = ParameterFloat("AucThreshold", default_value=0.80)
cache = CacheConfig(enable_caching=True, expire_after="P30D")

proc = SKLearnProcessor(framework_version="1.2-1", role=role, instance_type="ml.m5.large",
                        instance_count=1, sagemaker_session=session)
step_process = ProcessingStep("Process", cache_config=cache, step_args=proc.run(
    code="src/preprocess.py", inputs=[ProcessingInput(source=input_uri, destination="/opt/ml/processing/input")],
    outputs=[ProcessingOutput(output_name=n, source=f"/opt/ml/processing/{n}") for n in ("train", "validation", "test")]))

image = image_uris.retrieve("xgboost", session.boto_region_name, "1.7-1")
xgb = Estimator(image, role, instance_count=1, instance_type="ml.m5.xlarge", sagemaker_session=session,
                hyperparameters={"objective": "binary:logistic", "eval_metric": "auc", "num_round": 200})
outputs = step_process.properties.ProcessingOutputConfig.Outputs
step_train = TrainingStep("Train", step_args=xgb.fit({
    "train": TrainingInput(outputs["train"].S3Output.S3Uri, content_type="text/csv"),
    "validation": TrainingInput(outputs["validation"].S3Output.S3Uri, content_type="text/csv")}))

report = PropertyFile(name="Evaluation", output_name="evaluation", path="evaluation.json")
step_eval = ProcessingStep("Evaluate", property_files=[report], step_args=proc.run(
    code="src/evaluate.py",
    inputs=[ProcessingInput(step_train.properties.ModelArtifacts.S3ModelArtifacts, "/opt/ml/processing/model"),
            ProcessingInput(outputs["test"].S3Output.S3Uri, "/opt/ml/processing/test")],
    outputs=[ProcessingOutput(output_name="evaluation", source="/opt/ml/processing/evaluation")]))

model = Model(image_uri=image, model_data=step_train.properties.ModelArtifacts.S3ModelArtifacts,
              role=role, sagemaker_session=session)
step_register = ModelStep("Register", step_args=model.register(
    content_types=["text/csv"], response_types=["text/csv"], inference_instances=["ml.m5.large"],
    transform_instances=["ml.m5.large"], model_package_group_name="churn-model",
    approval_status="PendingManualApproval"))

gate = ConditionStep("CheckAUC",
    conditions=[ConditionGreaterThanOrEqualTo(JsonGet(step_name=step_eval.name, property_file=report,
                                                       json_path="metrics.auc.value"), auc_min)],
    if_steps=[step_register],
    else_steps=[FailStep("BelowThreshold", error_message="AUC below threshold")])

pipeline = Pipeline("churn-training", parameters=[input_uri, auc_min],
                    steps=[step_process, step_train, step_eval, gate], sagemaker_session=session)
# pipeline.upsert(role_arn=role); pipeline.start()   # billable: run only deliberately
print(pipeline.definition()[:300])
```

Approving the latest version from code:

```python
import boto3
sm = boto3.client("sagemaker")
latest = sm.list_model_packages(ModelPackageGroupName="churn-model",
                                SortBy="CreationTime", SortOrder="Descending")["ModelPackageSummaryList"][0]
sm.update_model_package(ModelPackageArn=latest["ModelPackageArn"], ModelApprovalStatus="Approved",
                        ApprovalDescription="AUC 0.87 on holdout; bias report reviewed")
```

## 7. AWS CLI implementation

```bash
aws sagemaker list-pipelines
aws sagemaker start-pipeline-execution --pipeline-name churn-training \
  --pipeline-parameters Name=AucThreshold,Value=0.82            # billable
aws sagemaker list-pipeline-execution-steps --pipeline-execution-arn <arn>
aws sagemaker retry-pipeline-execution --pipeline-execution-arn <arn> --client-request-token $(uuidgen)

aws sagemaker list-model-packages --model-package-group-name churn-model \
  --sort-by CreationTime --sort-order Descending
aws sagemaker update-model-package --model-package-arn <arn> --model-approval-status Approved

# EventBridge pattern that starts deployment when a version is approved
cat > approved.json <<'EOF'
{"source": ["aws.sagemaker"],
 "detail-type": ["SageMaker Model Package State Change"],
 "detail": {"ModelPackageGroupName": ["churn-model"], "ModelApprovalStatus": ["Approved"]}}
EOF
aws events put-rule --name churn-approved --event-pattern file://approved.json
```

## 8. Architecture diagram

```mermaid
flowchart LR
  S3[(S3 raw data)] --> P[Process]
  P --> T[Train]
  T --> E[Evaluate -> evaluation.json]
  E --> C{AUC >= threshold?}
  C -- yes --> R[Register model package\nPendingManualApproval]
  C -- no --> F[FailStep]
  R --> A{Reviewer approves}
  A -- Approved --> EB[EventBridge rule]
  EB --> CP[CodePipeline deploy staging -> prod]
```

## 9. Practical engineering scenario

Data scientists retrain a churn model monthly from a notebook, and twice a
worse model reached production. The engineer builds a SageMaker Pipeline
with a `ConditionStep` that compares the candidate's AUC to both a fixed
floor and the current production model's AUC (read from the registry),
plus a `ClarifyCheckStep` on DPPL. Passing models are registered as
`PendingManualApproval` with their evaluation report attached. A product
owner approves in Studio, which emits an EventBridge event that starts the
deployment pipeline. Every production model now has lineage back to its
data and code, and regressions are blocked automatically.

## 10. Hands-on lab

`aws-ml-course lab D3-L06-LAB` runs the same pipeline shape locally with no
AWS account:

1. A small local pipeline runner executes `process → train → evaluate →
   condition → register` with step caching (hash of inputs).
2. A **local model registry** (`output/registry.json`) stores versions,
   metrics and approval states; you approve a version and query "latest
   approved".
3. An experiment log records each run's parameters and metrics.
4. You raise the threshold and watch the condition route to the fail branch.

The optional AWS step prints the SageMaker pipeline definition and only
creates it after you confirm.

## 11. Common mistakes

- Hardcoding S3 paths between steps instead of using step properties, so the
  DAG order is wrong or stale outputs are used.
- Enabling caching on a step whose input URI is reused with new contents.
- Registering every model as `Approved`, which removes the human or
  automated gate.
- Using Step Functions for pure SageMaker training flows and losing
  built-in lineage, or forcing non-ML integrations into SageMaker Pipelines.
- Not attaching metrics and evaluation reports to the model package, so
  approvers cannot make an informed decision.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Step fails with `AccessDenied` on S3 | Pipeline role or job role lacks bucket/KMS access | Add scoped `s3:GetObject`/`PutObject` and `kms:Decrypt`/`GenerateDataKey` |
| `ConditionStep` always false | Wrong `json_path` or the evaluation script writes another structure | Print `evaluation.json`; match the path exactly |
| Step unexpectedly skipped | Cache hit | Change inputs or disable caching for that step |
| Execution stuck on `CallbackStep` | External system never sent `SendPipelineExecutionStepSuccess` | Check SQS consumer; set a timeout |
| Deployment didn't start after approval | EventBridge pattern mismatch | Compare the event in CloudTrail/EventBridge archive with the pattern |
| `CAPACITY_ERROR` | Instance type unavailable | Add a `RetryPolicy` or choose another type |

## 13. Certification examination questions

**Q1.** A pipeline must register a model ONLY if its validation AUC is at
least 0.85. Which SageMaker Pipelines construct implements this?

A. A `TuningStep` objective
B. A `ConditionStep` that reads the metric from a `PropertyFile` with `JsonGet`
C. A `LambdaStep` that deletes bad models
D. A CloudWatch alarm on the training job

<details><summary>Answer</summary>

**B.** The evaluation step writes metrics to a JSON property file and the
`ConditionStep` routes to `RegisterModel` or `FailStep`.
</details>

**Q2.** Platform engineers must deploy a model automatically as soon as a
reviewer approves it in the SageMaker Model Registry. Which solution has the
LEAST operational overhead?

A. A cron job that polls `list-model-packages` every minute
B. An EventBridge rule on `SageMaker Model Package State Change` with `ModelApprovalStatus = Approved` that starts the deployment pipeline
C. Emailing the platform team
D. A SageMaker Model Monitor schedule

<details><summary>Answer</summary>

**B.** Approval changes emit EventBridge events; a rule triggers deployment
without polling.
</details>

**Q3.** A pipeline reruns an unchanged, expensive preprocessing step every
day. How can the team avoid paying for it again?

A. Use a larger instance
B. Enable step caching on the processing step
C. Use a `FailStep`
D. Switch to batch transform

<details><summary>Answer</summary>

**B.** With caching, a step with identical arguments reuses its previous
successful output.
</details>

## 14. Knowledge assessment

1. How does SageMaker Pipelines determine the order of steps?
2. What are the three approval statuses of a model package?
3. When would you choose Step Functions instead of SageMaker Pipelines?

<details><summary>Model answers</summary>

1. From data dependencies (one step's properties used as another's inputs)
   and explicit `depends_on`.
2. `PendingManualApproval`, `Approved`, `Rejected`.
3. When the workflow integrates many non-SageMaker services, needs human
   approval with long waits, complex error handling, or general application
   orchestration.
</details>

Interactive: `aws-ml-course quiz D3-L06`.

## 15. Key takeaways

- SageMaker Pipelines: DAG of managed ML steps with parameters, properties,
  conditions, caching, retries and lineage.
- Quality gate: evaluation → `PropertyFile` → `ConditionStep` → register or fail.
- Model Registry: groups, immutable versions, approval statuses, metrics.
- Approval event → EventBridge → deployment pipeline separates training from
  deployment.

## 16. Official documentation and references

- SageMaker Pipelines overview: https://docs.aws.amazon.com/sagemaker/latest/dg/pipelines.html
- Pipeline step types: https://docs.aws.amazon.com/sagemaker/latest/dg/build-and-manage-steps-types.html
- Step caching: https://docs.aws.amazon.com/sagemaker/latest/dg/pipelines-caching.html
- Model Registry: https://docs.aws.amazon.com/sagemaker/latest/dg/model-registry.html
- Update model approval status: https://docs.aws.amazon.com/sagemaker/latest/dg/model-registry-approve.html
- SageMaker events in EventBridge: https://docs.aws.amazon.com/sagemaker/latest/dg/automating-sagemaker-with-eventbridge.html
- SageMaker Projects: https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-projects.html
