# D2-L06 · SageMaker Experiments, Reproducibility, Model Registry, and Fine-tuning

> **Domain 2 · Tasks 2.2, 2.3** · ~45 minutes · Related: `D3-L06-LAB`, Project P2, Project P4
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

ML development produces hundreds of runs. Without tracking, nobody can answer
"which data, code and hyperparameters produced the model in production?".
This lesson covers experiment tracking (**SageMaker Experiments** and
**managed MLflow on SageMaker AI**), reproducibility practices, the
**SageMaker Model Registry** (model package groups, versions, approval
status, lineage), **model cards** for governance, and importing or
fine-tuning pre-trained models.

## 2. Learning objectives

1. Track parameters, metrics and artifacts for each run and compare runs.
2. List what must be versioned to reproduce a model (data, code, environment,
   hyperparameters, seeds).
3. Register models as versioned model packages with metrics and approval
   status, and use approvals to gate deployment.
4. Use model cards and lineage tracking for governance.
5. Choose between training from scratch, fine-tuning and importing external
   models.

## 3. Technical foundations

**Reproducibility** requires capturing:

| Ingredient | How |
|---|---|
| Data | Immutable, versioned S3 prefixes (or S3 object versions), dataset manifest with row counts and hashes |
| Code | Git commit SHA stored as a tag/parameter |
| Environment | Container image digest, `requirements.txt` with pinned versions |
| Configuration | Hyperparameters, feature list |
| Randomness | Seeds (`random_state`, framework seeds); note GPU non-determinism |
| Outputs | Model artifact URI, metrics, evaluation report |

**Experiment tracking** stores these per run so you can compare and roll
back. **Lineage** links artifacts (dataset → processing job → training job →
model → endpoint) as a graph.

## 4. Detailed explanations

### Experiment tracking options

- **Managed MLflow on SageMaker AI:** an MLflow Tracking Server managed by
  SageMaker; use the standard `mlflow` client (`log_param`, `log_metric`,
  `log_artifact`, autologging) and the MLflow UI; models can be registered to
  the SageMaker Model Registry. Recommended for new projects.
- **SageMaker Experiments (`sagemaker.experiments.Run`):** experiments → runs
  with parameters, metrics, artifacts; training/processing jobs launched
  inside a run context are associated automatically; visualised in Studio.

### SageMaker Model Registry

- **Model package group:** one per use case (e.g. `churn-model`).
- **Model package (version):** inference image + model artifact + metadata:
  metrics (`ModelMetrics` — model quality, bias, explainability reports in
  S3), approval status, description, customer metadata, drift baselines.
- **Approval status:** `PendingManualApproval` → `Approved` / `Rejected`.
  Status changes emit **EventBridge** events
  (`SageMaker Model Package State Change`) that can trigger deployment
  pipelines (D3-L06, D3-L08).
- **Cross-account:** a central registry account can share model package
  groups with resource policies; deployment accounts deploy approved versions.
- Registry also supports collections and model cards linkage.

### Model cards and governance

**SageMaker Model Cards** document intended use, risk rating, training
details, evaluation results and ethical considerations; can be exported to
PDF for audit. **SageMaker Model Dashboard** gives a fleet view of models,
endpoints and monitoring status. **ML Lineage Tracking** records entities and
associations automatically for SageMaker jobs.

### Fine-tuning and importing models

- **Transfer learning / fine-tuning:** start from pre-trained weights and
  train on your labelled data — less data and compute than from scratch.
  JumpStart offers fine-tuning for many models; Bedrock offers model
  customisation for supported FMs (D2-L09).
- **Importing external models:** bring a model trained elsewhere — package the
  artifact (`model.tar.gz`) with a compatible framework container for a
  SageMaker endpoint; or use **Bedrock Custom Model Import** for supported
  open-weight architectures (D3-L09).
- **[C01 only]** C01 listed "using custom datasets to fine-tune pre-trained
  models (Bedrock, JumpStart)" and "reducing model size (data types, pruning,
  compression)" in 2.2. C02 reframes customisation under FM skills and removed
  the model-size skill, but quantisation and pruning remain useful practice
  **[Advanced]**.

## 5. AWS service architecture

```
Training/Processing jobs ──► Experiment runs (MLflow / SageMaker Experiments): params, metrics, artifacts
             │
             └─► Lineage graph (dataset → job → model artifact)
Best run ─► RegisterModel ─► Model package group "churn-model" v12 (PendingManualApproval, metrics, model card)
                                  │ approve (human or automated gate)
                                  ▼
                     EventBridge "Model Package State Change" ─► deployment pipeline (staging → prod)
```

## 6. Python implementation

Track runs with MLflow on a SageMaker managed tracking server:

```python
import mlflow
mlflow.set_tracking_uri(tracking_server_arn)          # arn:aws:sagemaker:...:mlflow-tracking-server/...
mlflow.set_experiment("churn")
with mlflow.start_run(run_name="xgb-depth5"):
    mlflow.log_params({"max_depth": 5, "eta": 0.1, "git_sha": git_sha, "data_version": "v7"})
    model.fit(X_train, y_train)
    mlflow.log_metric("validation_auc", auc)
    mlflow.sklearn.log_model(model, "model", registered_model_name="churn-model")
```

Register a model package with metrics and approval status (boto3):

```python
import boto3
sm = boto3.client("sagemaker")
sm.create_model_package_group(ModelPackageGroupName="churn-model",
                              ModelPackageGroupDescription="Monthly churn classifier")
resp = sm.create_model_package(
    ModelPackageGroupName="churn-model",
    ModelApprovalStatus="PendingManualApproval",
    InferenceSpecification={
        "Containers": [{"Image": sklearn_image_uri, "ModelDataUrl": model_s3_uri}],
        "SupportedContentTypes": ["text/csv"], "SupportedResponseMIMETypes": ["text/csv"],
    },
    ModelMetrics={"ModelQuality": {"Statistics": {"ContentType": "application/json",
                                                  "S3Uri": f"s3://{bucket}/eval/v12/evaluation.json"}}},
    CustomerMetadataProperties={"git_sha": git_sha, "data_version": "v7"},
)
# Later, after review:
sm.update_model_package(ModelPackageArn=resp["ModelPackageArn"], ModelApprovalStatus="Approved",
                        ApprovalDescription="AUC 0.87 > 0.85 threshold; bias report reviewed")
```

The lab `D3-L06-LAB` implements a local registry with the same semantics
(versions, approval states, "latest approved" lookup).

## 7. AWS CLI implementation

```bash
aws sagemaker list-model-packages --model-package-group-name churn-model \
  --sort-by CreationTime --sort-order Descending \
  --query 'ModelPackageSummaryList[].{v:ModelPackageVersion,status:ModelApprovalStatus,arn:ModelPackageArn}'
aws sagemaker describe-model-package --model-package-name <arn> --query '{Metrics:ModelMetrics,Meta:CustomerMetadataProperties}'
aws sagemaker update-model-package --model-package-arn <arn> --model-approval-status Approved
# Lineage: what produced this artifact?
aws sagemaker list-associations --destination-arn <artifact-arn> --max-results 10
```

## 8. Architecture diagram

```mermaid
flowchart LR
  DATA[(Data v7)] --> TJ[Training job]
  CODE[Git SHA] --> TJ
  IMG[Image digest] --> TJ
  TJ --> RUN[Experiment run<br/>params, metrics]
  TJ --> ART[(model.tar.gz)]
  ART --> MP[Model package v12<br/>PendingManualApproval]
  RUN --> MP
  MP -->|Approved| EB[EventBridge] --> DEP[Deploy pipeline]
  MP -->|Rejected| ARCH[Archive]
```

## 9. Practical engineering scenario

An auditor asks which data produced a credit model's decision in March. The
team can answer because: the endpoint's model maps to model package v12 in
the registry; its metadata records `data_version=v7` (an immutable S3 prefix
with S3 versioning), `git_sha`, and the container image digest; the model card
records intended use and evaluation; lineage links the processing and
training jobs. Re-running the pipeline with those inputs reproduces metrics
within tolerance.

## 10. Hands-on lab

`D3-L06-LAB` (pipeline lab) builds a local model registry with approval
states and an experiment log; `D2-L05-LAB` records every tuning trial's
parameters and metrics in `output/trials.jsonl` — inspect it to compare runs.

## 11. Common mistakes

- Overwriting training data in place (no data versioning).
- Deploying the "latest" model rather than the latest **approved** model.
- Not recording code version and environment with each model.
- Registering models without evaluation metrics, making approval subjective.
- Fine-tuning with a high learning rate (catastrophic forgetting).

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Cannot reproduce metrics | Unpinned dependencies, unseeded randomness, changed data | Pin versions/image digests, set seeds, immutable data versions |
| Deployment pipeline didn't trigger after approval | EventBridge rule pattern mismatch | Match `detail-type: SageMaker Model Package State Change` and `ModelApprovalStatus: Approved` |
| `ValidationException` creating model package | Missing inference specification fields | Provide image, model data URL, content types |

## 13. Certification examination questions

**Q1.** A company requires that only reviewed models reach production and
that deployment starts automatically after approval. What is the BEST design?

A. Store models in S3 and email reviewers.
B. Register models in SageMaker Model Registry with `PendingManualApproval` and trigger deployment from the EventBridge approval event.
C. Deploy every trained model to production and roll back if needed.
D. Use SageMaker Experiments to deploy the best run.

<details><summary>Answer</summary>

**B.** The registry's approval status plus EventBridge integration provides a
gated, automated workflow.
</details>

**Q2.** Which items are needed to reproduce a training run? (Choose 3.)

A. Data version
B. Code commit
C. Endpoint instance count
D. Container image/dependency versions
E. CloudWatch dashboard name

<details><summary>Answer</summary>

**A, B and D.** Inference infrastructure (C) and dashboards (E) don't affect
training reproducibility.
</details>

**Q3.** A team wants a managed, open-source-compatible way to log parameters
and metrics from notebooks and training jobs and compare runs. Which option?

A. Amazon CloudWatch Logs
B. Managed MLflow on Amazon SageMaker AI
C. AWS CloudTrail
D. Amazon QuickSight

<details><summary>Answer</summary>

**B.** Managed MLflow provides experiment tracking with the MLflow API/UI.
</details>

## 14. Knowledge assessment

1. What is a model package group?
2. Which EventBridge event signals an approval?
3. Why record the image digest instead of the tag?

<details><summary>Model answers</summary>

1. A registry collection of versioned model packages for one use case.
2. `SageMaker Model Package State Change` with `ModelApprovalStatus` =
   `Approved`.
3. Tags like `latest` are mutable; the digest identifies the exact image bytes.
</details>

Interactive: `aws-ml-course quiz D2-L06`.

## 15. Key takeaways

- Track every run (MLflow or SageMaker Experiments) with data, code,
  environment, config and seed.
- Model Registry: groups, versions, metrics, approval status → EventBridge →
  deployment.
- Model cards and lineage support governance and audits.
- Fine-tune pre-trained models when data/compute are limited; guard against
  catastrophic forgetting.

## 16. Official documentation and references

- Model Registry: https://docs.aws.amazon.com/sagemaker/latest/dg/model-registry.html
- Model approval status: https://docs.aws.amazon.com/sagemaker/latest/dg/model-registry-approve.html
- Managed MLflow on SageMaker AI: https://docs.aws.amazon.com/sagemaker/latest/dg/mlflow.html
- SageMaker Experiments: https://docs.aws.amazon.com/sagemaker/latest/dg/experiments.html
- Model cards: https://docs.aws.amazon.com/sagemaker/latest/dg/model-cards.html
- ML lineage tracking: https://docs.aws.amazon.com/sagemaker/latest/dg/lineage-tracking.html
