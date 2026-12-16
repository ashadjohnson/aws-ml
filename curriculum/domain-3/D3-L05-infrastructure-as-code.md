# D3-L05 · Infrastructure as Code for ML: CloudFormation, CDK, and Terraform

> **Domain 3 · Task 3.2 Provision and configure resources** · ~60 minutes · Related: `D3-L07-LAB`, `D4-L07-LAB`, Project P4
> Exam scope: MLA-C02 and MLA-C01. CloudFormation and AWS CDK are exam topics. Terraform is labelled **[Advanced]**: it is widely used in industry and in this course's labs, but it is not an AWS service and is not tested.

## 1. Lesson overview

ML systems are more than a model: buckets, roles, KMS keys, VPC endpoints,
SageMaker domains, endpoints, pipelines, Step Functions state machines and
alarms. Creating them by clicking in the console is not repeatable,
reviewable or recoverable. **Infrastructure as code (IaC)** describes the
infrastructure in versioned text files that a tool turns into real
resources. This lesson covers AWS CloudFormation (stacks, templates,
change sets, drift detection, stack policies), the AWS Cloud Development
Kit (CDK, constructs that synthesise to CloudFormation), and Terraform
[Advanced]. You will learn which ML resources belong in IaC, how to
parameterise environments, and how to keep cost and deletion safe.

## 2. Learning objectives

1. Explain why IaC improves repeatability, review, auditability and
   disaster recovery for ML infrastructure.
2. Read and write a CloudFormation template that creates an encrypted S3
   bucket, an execution role and a SageMaker model/endpoint configuration.
3. Use change sets, stack outputs, cross-stack references, drift detection
   and `DeletionPolicy: Retain` correctly.
4. Describe how CDK constructs (L1, L2, L3) synthesise to CloudFormation and
   when CDK is a better fit than raw templates.
5. [Advanced] Read a Terraform configuration, explain state and plan/apply,
   and compare it with CloudFormation.

## 3. Technical foundations

**Declarative vs imperative.** IaC tools are declarative: you describe the
desired end state ("a bucket with SSE-KMS and versioning"), and the engine
computes the create/update/delete calls. Scripts with boto3 are imperative:
you write each call and handle ordering, retries and rollback yourself.

**CloudFormation building blocks.**

| Concept | Meaning |
|---|---|
| Template | JSON/YAML with `Parameters`, `Mappings`, `Conditions`, `Resources`, `Outputs` |
| Stack | One deployed instance of a template; created, updated and deleted as a unit |
| Change set | A preview of the changes an update will make (add/modify/replace/remove) |
| Drift detection | Compares the live resource configuration with the template |
| Nested stacks / StackSets | Reuse templates; deploy to many accounts/Regions |
| `DeletionPolicy` | `Delete`, `Retain`, `Snapshot` for a resource when the stack is deleted |
| `UpdateReplacePolicy` | What happens to the old physical resource when an update requires replacement |
| Stack policy | Prevents updates to protected resources |
| Rollback | A failed create/update rolls back to the last good state |

**Intrinsic functions** like `!Ref`, `!GetAtt`, `!Sub`, `!ImportValue` link
resources so CloudFormation knows the dependency order.

**AWS CDK** lets you write infrastructure in Python/TypeScript. `cdk synth`
produces a CloudFormation template; `cdk deploy` deploys it. L1 constructs
(`CfnModel`) map one-to-one to CloudFormation resources; L2 constructs add
defaults and helper methods (`bucket.grant_read(role)`); L3 "patterns"
combine several resources.

**[Advanced] Terraform** uses HCL, providers (`hashicorp/aws`) and a **state
file** that maps configuration to real resource IDs. `terraform plan` shows
the diff; `terraform apply` executes it; `terraform destroy` removes
everything in state. State must be stored remotely (S3 backend with locking)
and protected, because it can contain sensitive values.

## 4. Detailed explanations

### What belongs in IaC for ML

| Put in IaC | Usually created by ML tooling at run time |
|---|---|
| S3 buckets, bucket policies, KMS keys | Training jobs, processing jobs |
| IAM roles for SageMaker, Lambda, Step Functions | HPO tuning jobs |
| VPC, subnets, security groups, VPC endpoints | Model artifacts in S3 |
| SageMaker domain, user profiles, ECR repositories | Model package versions in the registry |
| Endpoint configuration + endpoint for production | Experiment runs |
| SageMaker Pipeline definition, Step Functions state machine, EventBridge rules | Batch transform jobs |
| CloudWatch alarms, dashboards, SNS topics, budgets | |

Long-running, shared, security-relevant infrastructure goes in IaC. Jobs are
ephemeral and created by pipelines that are themselves defined in IaC.

### SageMaker resources in CloudFormation

The three-step deployment maps directly to resource types:

- `AWS::SageMaker::Model` – container image, model data URL, execution role,
  optional `VpcConfig` and `EnableNetworkIsolation`.
- `AWS::SageMaker::EndpointConfig` – production variants (instance type,
  initial count, variant weight), `KmsKeyId`, `DataCaptureConfig`,
  `AsyncInferenceConfig`, `ServerlessConfig`.
- `AWS::SageMaker::Endpoint` – references the endpoint config. Changing the
  config name triggers a blue/green update of the endpoint, and you can set
  `DeploymentConfig` with canary/linear traffic shifting and auto-rollback
  alarms (see D3-L08).

Other useful types: `AWS::SageMaker::Pipeline`, `AWS::SageMaker::ModelPackageGroup`,
`AWS::SageMaker::Domain`, `AWS::SageMaker::MonitoringSchedule`,
`AWS::SageMaker::FeatureGroup`, `AWS::ApplicationAutoScaling::ScalableTarget`
and `ScalingPolicy` for endpoint autoscaling.

### Environments and parameters

Use one template with `Parameters` (environment, instance type, model data
URL) and `Mappings`/`Conditions` (for example, production gets two
instances and data capture). Deploy separate stacks per environment
(`mla-dev`, `mla-prod`), ideally in separate accounts. Pass values between
stacks with `Outputs` + `Export` and `!ImportValue`, or SSM Parameter Store.

### Protecting data and cost

- `DeletionPolicy: Retain` on buckets with training data and on KMS keys,
  so deleting a stack does not destroy data.
- Termination protection on production stacks.
- Review the **change set** before updating; a "Replacement: True" on a
  database or bucket is a red flag.
- Tag every resource (`Tags` property, or stack-level tags that propagate)
  so Cost Explorer can attribute spend (see D4-L04).
- Never put secrets in templates or parameters with defaults. Use dynamic
  references (`{{resolve:secretsmanager:...}}`) or `NoEcho` parameters.

### CDK vs CloudFormation vs Terraform

| | CloudFormation | CDK | Terraform [Advanced] |
|---|---|---|---|
| Language | YAML/JSON | Python, TypeScript, Java, C#, Go | HCL |
| State | Managed by the service | Managed (CloudFormation) | State file you store |
| Multi-cloud | No | No | Yes |
| Abstractions | Modules, nested stacks | Constructs, loops, unit tests | Modules |
| Exam relevance | High | Medium | Not tested |

Choose CDK when developers prefer code, need loops and reusable constructs,
and want unit tests on infrastructure. Choose raw CloudFormation for simple,
reviewable templates and Service Catalog products. SageMaker Projects use
Service Catalog with CloudFormation templates to give teams pre-approved MLOps
templates.

## 5. AWS service architecture

A typical ML platform deployment uses three stacks:

1. **Foundation stack** (rarely changes): VPC with private subnets, VPC
   endpoints (S3 gateway, SageMaker API/runtime, ECR, CloudWatch Logs, STS,
   KMS interface endpoints), KMS key, data and artifact buckets.
2. **Platform stack**: SageMaker domain, roles, ECR repositories, model
   package group, pipeline definition, EventBridge rules, SNS topic.
3. **Serving stack** per model: model, endpoint config, endpoint, scaling
   target and policy, alarms.

CodePipeline/CodeBuild (D3-L08) deploy these stacks with change-set review
and manual approval before production.

## 6. Python implementation

The CDK app below (Python) synthesises an encrypted bucket, a SageMaker
execution role with scoped S3 access, and an endpoint. It is reference
code: `cdk deploy` would create billable resources, so the course never runs
it automatically.

```python
# app.py  (pip install aws-cdk-lib constructs)
from aws_cdk import App, Stack, RemovalPolicy, Tags, CfnParameter
from aws_cdk import aws_s3 as s3, aws_iam as iam, aws_kms as kms
from aws_cdk import aws_sagemaker as sm
from constructs import Construct


class ServingStack(Stack):
    def __init__(self, scope: Construct, cid: str, **kw) -> None:
        super().__init__(scope, cid, **kw)
        image = CfnParameter(self, "ImageUri")
        model_data = CfnParameter(self, "ModelDataUrl")

        key = kms.Key(self, "MlKey", enable_key_rotation=True,
                      removal_policy=RemovalPolicy.RETAIN)
        bucket = s3.Bucket(self, "Artifacts", encryption=s3.BucketEncryption.KMS,
                           encryption_key=key, versioned=True, enforce_ssl=True,
                           block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
                           removal_policy=RemovalPolicy.RETAIN)

        role = iam.Role(self, "ExecRole",
                        assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"))
        bucket.grant_read(role)            # L2 helper writes a scoped policy
        key.grant_decrypt(role)

        model = sm.CfnModel(self, "Model", execution_role_arn=role.role_arn,
            primary_container=sm.CfnModel.ContainerDefinitionProperty(
                image=image.value_as_string, model_data_url=model_data.value_as_string))
        config = sm.CfnEndpointConfig(self, "Config", kms_key_id=key.key_arn,
            production_variants=[sm.CfnEndpointConfig.ProductionVariantProperty(
                variant_name="AllTraffic", model_name=model.attr_model_name,
                instance_type="ml.m5.large", initial_instance_count=2,
                initial_variant_weight=1.0)])
        sm.CfnEndpoint(self, "Endpoint", endpoint_config_name=config.attr_endpoint_config_name)
        Tags.of(self).add("Project", "mla-academy")


app = App()
ServingStack(app, "mla-serving-dev")
app.synth()
```

Infrastructure can be unit tested before deployment:

```python
from aws_cdk.assertions import Template
template = Template.from_stack(ServingStack(App(), "test"))
template.has_resource_properties("AWS::S3::Bucket", {
    "BucketEncryption": {"ServerSideEncryptionConfiguration": [
        {"ServerSideEncryptionByDefault": {"SSEAlgorithm": "aws:kms"}}]}})
template.resource_count_is("AWS::SageMaker::Endpoint", 1)
```

## 7. AWS CLI implementation

```bash
# Validate, then preview with a change set before deploying
aws cloudformation validate-template --template-body file://serving.yaml
aws cloudformation create-change-set --stack-name mla-serving-dev \
  --change-set-name preview-1 --template-body file://serving.yaml \
  --parameters ParameterKey=ImageUri,ParameterValue=<image> \
               ParameterKey=ModelDataUrl,ParameterValue=s3://<bucket>/model.tar.gz \
  --capabilities CAPABILITY_IAM --change-set-type CREATE
aws cloudformation describe-change-set --stack-name mla-serving-dev --change-set-name preview-1
aws cloudformation execute-change-set --stack-name mla-serving-dev --change-set-name preview-1   # billable

# Operate
aws cloudformation describe-stacks --stack-name mla-serving-dev --query 'Stacks[0].Outputs'
aws cloudformation detect-stack-drift --stack-name mla-serving-dev
aws cloudformation update-termination-protection --enable-termination-protection --stack-name mla-serving-prod

# Clean up (the endpoint stops billing; retained buckets/keys must be removed manually)
aws cloudformation delete-stack --stack-name mla-serving-dev
```

[Advanced] Terraform equivalent workflow: `terraform init`, `terraform
validate`, `terraform plan -out tfplan`, `terraform apply tfplan`,
`terraform destroy`.

## 8. Architecture diagram

```mermaid
flowchart LR
  Dev[Engineer commits template] --> Repo[(Git repository)]
  Repo --> CB[CodeBuild: lint, cfn-lint, cdk synth, unit tests]
  CB --> CS[CloudFormation change set]
  CS --> Approve{Manual approval}
  Approve -->|approved| Stack[Stack update]
  Stack --> SM[SageMaker model / endpoint config / endpoint]
  Stack --> IAM[IAM roles]
  Stack --> KMS[KMS key + S3 buckets]
  Stack --> CW[Alarms + scaling policy]
```

## 9. Practical engineering scenario

A team created its production endpoint by hand. After an accidental deletion
it took two days to rebuild because nobody remembered the instance type,
environment variables, VPC settings and KMS key. The engineer writes a
CloudFormation template for the model, endpoint config (with data capture
and KMS), endpoint, autoscaling target and alarms. The bucket and key use
`DeletionPolicy: Retain`. Changes now go through a pull request, `cfn-lint`,
a change set that reviewers inspect, and a manual approval in CodePipeline.
Drift detection runs weekly and alerts when someone edits the endpoint in
the console. Recovery time drops from days to one pipeline run.

## 10. Hands-on lab

IaC appears in two labs:

- `aws-ml-course lab D3-L07-LAB` includes a Terraform [Advanced] module for
  the Step Functions state machine and EventBridge rule. The local steps
  run `terraform validate` only if Terraform is installed; `terraform apply`
  is an explicit AWS step that asks for confirmation.
- `aws-ml-course lab D4-L07-LAB` statically checks a secure-network
  configuration (VPC endpoints, security groups, no public subnets for
  training) with Python, then optionally validates it with Terraform.

Read the `terraform/` folders and identify the resources, variables,
outputs and tags. Compare them with the CloudFormation types listed above.

## 11. Common mistakes

- Hand-editing resources managed by a stack, which causes drift and failed
  updates.
- Updating without a change set and accidentally replacing a resource
  (renaming a bucket property that forces replacement).
- Deleting a stack that owns the only copy of training data (no `Retain`).
- Hardcoding account IDs, Regions or secrets in templates instead of using
  pseudo parameters (`AWS::AccountId`, `AWS::Region`) and dynamic references.
- Putting short-lived jobs (training jobs) in CloudFormation instead of in a
  pipeline.
- [Advanced] Keeping Terraform state on a laptop or committing it to Git.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `CREATE_FAILED` then `ROLLBACK_COMPLETE` | Invalid property, missing permission, quota | Read the first failed event in `describe-stack-events`; fix and recreate the stack |
| `UPDATE_ROLLBACK_FAILED` | A resource could not be restored (often changed outside the stack) | `continue-update-rollback`, optionally skipping resources |
| Endpoint stuck `Creating` then failed | Container health check (`/ping`) failed, role cannot read model data | Check CloudWatch logs `/aws/sagemaker/Endpoints/<name>` and role permissions |
| `InsufficientCapabilities` | Template creates IAM resources | Add `--capabilities CAPABILITY_IAM` or `CAPABILITY_NAMED_IAM` |
| Drift detected | Console edits | Revert the console change or update the template and redeploy |
| `ResourceLimitExceeded` | Instance quota | Request a quota increase or choose another instance type |

## 13. Certification examination questions

**Q1.** An ML team needs to recreate identical SageMaker endpoints, IAM roles
and S3 buckets in development, test and production accounts with peer review
of every change. Which approach meets these requirements with the LEAST
operational overhead?

A. Document console steps in a runbook
B. Write boto3 scripts that each engineer runs locally
C. Define the resources in AWS CloudFormation templates deployed through a pipeline
D. Copy the endpoint with the SageMaker console's clone feature

<details><summary>Answer</summary>

**C.** CloudFormation (or CDK, which synthesises to it) gives repeatable,
reviewable, version-controlled deployments to many accounts.
</details>

**Q2.** Before updating a production stack, an engineer must know whether any
resource will be replaced. What should they use?

A. Drift detection
B. A change set
C. Stack policy
D. CloudTrail

<details><summary>Answer</summary>

**B.** A change set previews the updates, including a `Replacement` flag.
Drift detection compares live resources with the template; it does not
preview changes.
</details>

**Q3.** Deleting a CloudFormation stack must NOT delete the S3 bucket that
holds labelled training data. What should be configured on the bucket?

A. `DeletionPolicy: Retain`
B. S3 Object Lock in governance mode only
C. A stack output
D. `DependsOn`

<details><summary>Answer</summary>

**A.** `DeletionPolicy: Retain` keeps the physical resource when the stack is
deleted.
</details>

## 14. Knowledge assessment

1. Which ML resources should be in IaC and which should be created by
   pipelines at run time? Give two examples of each.
2. What does an L2 CDK construct add compared with an L1 construct?
3. [Advanced] Why must Terraform state be stored remotely and protected?

<details><summary>Model answers</summary>

1. IaC: buckets/KMS keys/roles/VPC endpoints, endpoint + endpoint config,
   pipeline definitions, alarms. Run time: training jobs, processing jobs,
   HPO jobs, model package versions.
2. Sensible defaults (encryption, block public access), helper methods such
   as `grant_read`, and fewer lines; L1 is a raw one-to-one mapping.
3. State is the source of truth for resource IDs, must be shared and locked
   for team use, and may contain sensitive attributes.
</details>

Interactive: `aws-ml-course quiz D3-L05`.

## 15. Key takeaways

- IaC makes ML infrastructure repeatable, reviewable and recoverable.
- CloudFormation: templates, stacks, change sets, drift detection,
  `DeletionPolicy: Retain`, termination protection, rollback.
- CDK synthesises to CloudFormation and adds constructs and unit tests.
- Long-lived infrastructure in IaC; ephemeral jobs in pipelines.
- [Advanced] Terraform: plan/apply/destroy with remote, locked state.

## 16. Official documentation and references

- CloudFormation user guide: https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/Welcome.html
- Change sets: https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/using-cfn-updating-stacks-changesets.html
- DeletionPolicy attribute: https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/aws-attribute-deletionpolicy.html
- SageMaker resource types in CloudFormation: https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/AWS_SageMaker.html
- AWS CDK developer guide: https://docs.aws.amazon.com/cdk/v2/guide/home.html
- SageMaker Projects (MLOps templates): https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-projects.html
- [Advanced] Terraform AWS provider: https://registry.terraform.io/providers/hashicorp/aws/latest/docs
