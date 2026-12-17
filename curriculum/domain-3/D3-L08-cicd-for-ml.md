# D3-L08 · CI/CD for ML, Deployment Guardrails, and Automated Retraining

> **Domain 3 · Task 3.3 Automate and orchestrate ML workflows (CI/CD)** · ~60 minutes · Related: `D3-L06-LAB`, Project P4
> Exam scope: MLA-C02 and MLA-C01. CodeGuru Security / Amazon Inspector scanning in pipelines is emphasised in C02.

## 1. Lesson overview

ML systems change in three ways: **code** (features, training scripts,
inference handlers), **data** (new data, new labels) and **models** (new
versions). CI/CD for ML (MLOps) automates testing, building and deploying
all three safely. This lesson covers the AWS developer tools (CodeCommit
alternatives such as GitHub via CodeConnections, CodeBuild, CodePipeline,
CodeDeploy), Git workflows, SageMaker deployment guardrails (blue/green
with all-at-once, canary and linear traffic shifting, auto-rollback),
shadow testing, and continuous training triggered by schedules, new data or
drift.

## 2. Learning objectives

1. Design a pipeline with source, build/test, model training, staging
   deployment, approval and production deployment stages.
2. Explain the tests appropriate for ML code, data and models.
3. Configure SageMaker deployment guardrails (canary/linear/all-at-once with
   CloudWatch alarm auto-rollback) and shadow tests.
4. Describe Git flows (feature branches, trunk-based, Gitflow) and how
   merges trigger pipelines.
5. Design automated retraining triggers and the safeguards around them.

## 3. Technical foundations

| Service | Role in ML CI/CD |
|---|---|
| Source (GitHub, GitLab, Bitbucket via AWS CodeConnections; S3; ECR) | Triggers on push, merge or new image |
| AWS CodeBuild | Runs unit tests, linting, `cfn-lint`/`cdk synth`, builds containers, pushes to ECR, starts SageMaker Pipelines |
| AWS CodePipeline | Orchestrates stages with manual approval actions and CloudFormation deploy actions |
| AWS CodeDeploy | Blue/green and canary for Lambda/ECS/EC2 (SageMaker endpoints have their own guardrails) |
| SageMaker Projects | Templates that wire repo + CodePipeline + SageMaker Pipelines + registry |
| Amazon CodeGuru Security / Amazon Inspector | Scan code and container images for vulnerabilities |

**Two pipelines, one handoff.** A *model build* pipeline (SageMaker
Pipelines) produces registered model versions. A *model deploy* pipeline
(CodePipeline) deploys approved versions through staging to production.
The registry approval event connects them (D3-L06).

**SageMaker deployment guardrails.** When an endpoint is updated with a new
endpoint configuration, SageMaker uses **blue/green**: it provisions the new
(green) fleet, shifts traffic, monitors CloudWatch alarms during a baking
period, then terminates the old (blue) fleet. Traffic shifting modes:

- **All at once**: shift 100% after green is healthy; bake; rollback if alarms fire.
- **Canary**: shift a small portion (for example 10%), bake, then the rest.
- **Linear**: shift in equal steps (for example 20% every 5 minutes).
- **Rolling deployment**: update in batches of instances (useful for large
  GPU fleets where doubling capacity is expensive).

**Auto-rollback** uses CloudWatch alarms (latency, 5xx errors, model
metrics) listed in `AutoRollbackConfiguration`. If any alarm fires during
deployment or baking, traffic returns to blue.

**Shadow testing** sends a copy of production traffic to a shadow variant
whose responses are logged but not returned, to compare latency and output
before promotion.

## 4. Detailed explanations

### What to test

| Layer | Tests |
|---|---|
| Code | Unit tests for feature functions, inference handler `input_fn`/`predict_fn`/`output_fn`, linting, security scans |
| Data | Schema checks, null/range checks, Glue Data Quality or Deequ rules, drift vs training baseline |
| Model | Metric threshold vs baseline and vs production, bias checks (Clarify), latency/size budget, behavioural tests (invariance, directional) |
| Infrastructure | `cfn-lint`, CDK assertions, policy checks (no wildcard IAM) |
| Integration | Deploy to staging endpoint, invoke with sample payloads, load test |

### Git workflows

- **Feature branches + pull requests**: CI runs on every PR; merge to `main`
  triggers the deploy pipeline.
- **Trunk-based**: short-lived branches, frequent merges, feature flags.
- **Gitflow**: `develop`, `release/*`, `hotfix/*` branches; heavier but
  common in regulated teams.

Model artifacts and data are **not** stored in Git; Git stores code and
configuration, the registry stores model versions, S3 stores data (with
versioning).

### Continuous training (retraining)

Triggers:

1. **Schedule** (EventBridge Scheduler) – simple, predictable.
2. **New data volume** (S3 events, counts in a manifest).
3. **Drift or performance degradation** (Model Monitor violation alarms,
   ground-truth accuracy below threshold – D4-L01/L02).
4. **Code change** merged to `main`.

Safeguards: the retrained model must beat the current production model on
a held-out set (champion/challenger), pass bias and data-quality checks,
and go through the same approval and guarded deployment. Retraining is
never "auto-deploy whatever was trained".

## 5. AWS service architecture

GitHub (via CodeConnections) triggers CodePipeline on merge. **Build**:
CodeBuild runs `pytest`, `cfn-lint`, CodeGuru Security scan, builds the
inference image and pushes it to ECR (Amazon Inspector scans it). **Train**:
CodeBuild starts the SageMaker Pipeline and waits. **Staging**: on approval
event, CloudFormation deploys the endpoint stack to staging; CodeBuild runs
integration and load tests. **Approve**: manual approval action. **Prod**:
CloudFormation updates the production endpoint with canary traffic
shifting and auto-rollback alarms.

## 6. Python implementation

Deploy a new model version with canary traffic shifting and auto-rollback
using boto3 (reference code; it updates a live endpoint):

```python
import boto3
sm = boto3.client("sagemaker")

sm.update_endpoint(
    EndpointName="churn-prod",
    EndpointConfigName="churn-config-v7",
    DeploymentConfig={
        "BlueGreenUpdatePolicy": {
            "TrafficRoutingConfiguration": {
                "Type": "CANARY",
                "CanarySize": {"Type": "CAPACITY_PERCENT", "Value": 10},
                "WaitIntervalInSeconds": 600},
            "TerminationWaitInSeconds": 300,
            "MaximumExecutionTimeoutInSeconds": 3600},
        "AutoRollbackConfiguration": {
            "Alarms": [{"AlarmName": "churn-prod-5xx"}, {"AlarmName": "churn-prod-p99-latency"}]}})
```

A champion/challenger gate used in the pipeline's evaluation step:

```python
def promote(challenger: dict, champion: dict, min_gain=0.005, max_latency_ms=120, max_dppl=0.1) -> tuple[bool, str]:
    if challenger["auc"] < champion["auc"] + min_gain:
        return False, f"AUC {challenger['auc']:.3f} does not beat champion {champion['auc']:.3f}+{min_gain}"
    if challenger["p99_latency_ms"] > max_latency_ms:
        return False, "latency budget exceeded"
    if abs(challenger["dppl"]) > max_dppl:
        return False, "bias check failed"
    return True, "promote"

print(promote({"auc": .871, "p99_latency_ms": 80, "dppl": .03}, {"auc": .862}))
```

A `buildspec.yml` for the CI stage:

```yaml
version: 0.2
phases:
  install:
    commands: [pip install uv, uv sync]
  build:
    commands:
      - uv run pytest -q
      - uv run cfn-lint infra/*.yaml
      - docker build -t $ECR_URI:$CODEBUILD_RESOLVED_SOURCE_VERSION .
      - docker push $ECR_URI:$CODEBUILD_RESOLVED_SOURCE_VERSION
```

## 7. AWS CLI implementation

```bash
# Pipeline status and manual approval
aws codepipeline get-pipeline-state --name mla-deploy
aws codepipeline put-approval-result --pipeline-name mla-deploy --stage-name ApproveProd \
  --action-name Approve --token <token> --result summary="Staging tests passed",status=Approved

# Guarded endpoint update (canary + rollback) from a JSON file
aws sagemaker update-endpoint --endpoint-name churn-prod --endpoint-config-name churn-config-v7 \
  --deployment-config file://canary.json
aws sagemaker describe-endpoint --endpoint-name churn-prod --query '{s:EndpointStatus,c:EndpointConfigName}'

# Shadow test
aws sagemaker create-inference-experiment --name churn-v7-shadow --type ShadowMode \
  --endpoint-name churn-prod --role-arn <role> --shadow-mode-config file://shadow.json
```

## 8. Architecture diagram

```mermaid
flowchart LR
  G[Git merge to main] --> CP[CodePipeline]
  CP --> B[CodeBuild: tests, lint, scan, image -> ECR]
  B --> SP[SageMaker Pipeline: train/eval/register]
  SP --> R[(Model Registry)]
  R -- Approved event --> ST[Deploy staging + integration tests]
  ST --> MA{Manual approval}
  MA --> PR[Prod update: canary 10% -> 100%]
  PR -- alarm fires --> RB[Auto-rollback to blue]
```

## 9. Practical engineering scenario

A recommendation model update increased p99 latency from 90 ms to 400 ms;
because it was deployed all at once, every user was affected for an hour.
The engineer changes deployments to **canary** (10% for 10 minutes) with
auto-rollback alarms on p99 latency and 5xx rate, adds a load test in
staging, and runs a shadow test for model changes that alter feature
computation. The next slow model triggered the latency alarm during the
canary phase and rolled back automatically, affecting only 10% of traffic
for a few minutes.

## 10. Hands-on lab

This lesson uses the D3-L06 lab (`aws-ml-course lab D3-L06-LAB`): its local
registry and condition step implement champion/challenger promotion.
Project P4 (`aws-ml-course project P4`) adds a GitHub Actions/CodeBuild
style CI script that runs tests, validates the pipeline definition and
generates the canary deployment configuration. No AWS resources are
created unless you run the explicit AWS steps.

## 11. Common mistakes

- Deploying every retrained model automatically without comparing it with
  the production model.
- Testing only code, not data and model quality.
- No alarms in `AutoRollbackConfiguration`, so "guardrails" cannot roll back.
- Storing models or datasets in Git.
- Confusing CodeDeploy (Lambda/ECS/EC2) with SageMaker's built-in
  blue/green guardrails for endpoints.
- Shadow testing without comparing outputs, which only measures latency.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Update rolled back immediately | Alarm already in ALARM state or too sensitive | Check alarm history; tune thresholds and evaluation periods |
| Endpoint update fails with capacity error | Blue/green doubles capacity temporarily | Request quota, or use rolling deployment |
| CodeBuild cannot push to ECR | Role lacks `ecr:PutImage` / login | Add ECR permissions; `aws ecr get-login-password` |
| Pipeline triggered twice | Both push and PR events configured | Filter triggers by branch/event |
| Retraining loop runs constantly | Drift alarm never resets | Add cooldown and require new data before retraining |

## 13. Certification examination questions

**Q1.** A company wants to release a new model version to 10% of live traffic,
monitor latency and errors for 15 minutes, and automatically revert if
problems occur. Which solution requires the LEAST custom code?

A. Two endpoints and a Lambda function that changes Route 53 weights
B. SageMaker deployment guardrails with canary traffic shifting and CloudWatch alarm auto-rollback
C. A/B testing with production variants and manual weight updates
D. Batch transform

<details><summary>Answer</summary>

**B.** Blue/green canary with `AutoRollbackConfiguration` is built in.
</details>

**Q2.** Before promoting a new model, a team wants to compare its latency and
predictions on real production traffic without affecting responses to
users. What should they use?

A. Canary deployment
B. Shadow testing (shadow variant)
C. Multi-model endpoint
D. Serverless inference

<details><summary>Answer</summary>

**B.** Shadow variants receive copies of traffic; their responses are not
returned to users.
</details>

**Q3.** Which stage should run unit tests for the inference handler and build
the container image?

A. AWS CodeBuild in the CI stage
B. SageMaker Model Monitor
C. Amazon EventBridge
D. AWS Glue

<details><summary>Answer</summary>

**A.** CodeBuild runs tests and builds/pushes images within CodePipeline.
</details>

## 14. Knowledge assessment

1. Name four kinds of tests in an ML CI/CD pipeline.
2. What is the difference between canary and linear traffic shifting?
3. List three retraining triggers and one safeguard.

<details><summary>Model answers</summary>

1. Unit tests on code, data schema/quality checks, model metric thresholds
   vs champion, bias checks, infrastructure linting, integration/load tests.
2. Canary shifts a small portion, bakes, then shifts the rest; linear
   shifts equal increments at fixed intervals.
3. Schedule, new data arrival, drift/performance alarm, code change.
   Safeguard: challenger must beat champion and pass approval + guarded
   deployment.
</details>

Interactive: `aws-ml-course quiz D3-L08`.

## 15. Key takeaways

- Separate model-build and model-deploy pipelines, joined by registry approval.
- Test code, data, model and infrastructure.
- SageMaker guardrails: blue/green with all-at-once, canary, linear or
  rolling, plus alarm-based auto-rollback; shadow tests before promotion.
- Retraining is triggered by schedule, data or drift, but promotion still
  requires champion/challenger checks and approval.

## 16. Official documentation and references

- Deployment guardrails: https://docs.aws.amazon.com/sagemaker/latest/dg/deployment-guardrails.html
- Blue/green canary traffic shifting: https://docs.aws.amazon.com/sagemaker/latest/dg/deployment-guardrails-blue-green-canary.html
- Auto-rollback configuration: https://docs.aws.amazon.com/sagemaker/latest/dg/deployment-guardrails-configuration.html
- Shadow tests: https://docs.aws.amazon.com/sagemaker/latest/dg/shadow-tests.html
- MLOps with SageMaker Projects: https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-projects-whatis.html
- CodePipeline user guide: https://docs.aws.amazon.com/codepipeline/latest/userguide/welcome.html
- CodeBuild buildspec reference: https://docs.aws.amazon.com/codebuild/latest/userguide/build-spec-ref.html
- Amazon Inspector ECR scanning: https://docs.aws.amazon.com/inspector/latest/user/scanning-ecr.html
