# D4-L05 · IAM and Least Privilege for ML Workloads

> **Domain 4 · Task 4.3 Secure AWS resources** · ~75 minutes · Related: `D4-L05-LAB`, Project P5
> Exam scope: MLA-C02 and MLA-C01. Bedrock API keys vs IAM credentials is a C02 addition.

## 1. Lesson overview

Every ML component acts through an IAM identity: data scientists in
Studio, the SageMaker execution role that training jobs assume, Lambda
functions that invoke endpoints, pipelines that pass roles to jobs. Overly
broad permissions are the most common ML security finding. This lesson
covers IAM policy evaluation, SageMaker execution roles and `iam:PassRole`,
resource-based policies, condition keys specific to SageMaker
(`sagemaker:VpcSubnets`, `sagemaker:VolumeKmsKey`,
`sagemaker:NetworkIsolation`), SageMaker Role Manager, permission
boundaries and SCPs, IAM Access Analyzer, and credential choices for
Amazon Bedrock.

## 2. Learning objectives

1. Explain identity-based vs resource-based policies and IAM's evaluation
   logic (explicit deny > allow; SCPs and boundaries limit maximum
   permissions).
2. Design separate roles for personas (data scientist, ML engineer, MLOps
   pipeline, inference consumer) and services (execution role).
3. Use `iam:PassRole` with conditions and SageMaker condition keys to
   enforce VPC, encryption and network isolation.
4. Use IAM Access Analyzer to validate policies, find external access, and
   generate least-privilege policies from CloudTrail activity.
5. Choose between IAM credentials and Bedrock API keys and apply
   least privilege to model invocation.

## 3. Technical foundations

**Policy types.**

| Type | Attached to | Purpose |
|---|---|---|
| Identity-based | Users, groups, roles | What this principal can do |
| Resource-based | S3 bucket, KMS key, ECR repo, model package group, Lambda | Who can access this resource (enables cross-account) |
| Permissions boundary | User/role | Maximum permissions the identity can ever have |
| SCP / RCP (Organizations) | Accounts/OUs | Maximum permissions for everyone in the account |
| Session policy | STS session | Further restricts a session |

**Evaluation**: a request is allowed only if an applicable policy allows it
and nothing explicitly denies it; SCPs, boundaries and session policies
must also allow it. Cross-account access needs both the identity policy in
the caller's account and the resource policy in the owner's account.

**The SageMaker execution role** is assumed by SageMaker (trust policy
principal `sagemaker.amazonaws.com`) when running training, processing,
endpoints and Studio apps. It needs access to data in S3, ECR images, KMS
keys, CloudWatch Logs, and VPC ENI management when using VPC config.

**`iam:PassRole`**: to start a job that uses a role, the caller needs
`iam:PassRole` on that role. Restrict the resource ARN and add
`"Condition": {"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}}`.

## 4. Detailed explanations

### Persona-based access

| Persona | Typical permissions |
|---|---|
| Data scientist | Studio, create training/processing jobs in VPC with KMS, read curated data prefixes, no endpoint deployment in prod |
| ML engineer | Create pipelines, models, endpoints in non-prod; register models |
| MLOps pipeline role | Deploy approved model packages to prod via CloudFormation |
| Application | `sagemaker:InvokeEndpoint` on one endpoint ARN only; `bedrock:InvokeModel` on specific model ARNs |
| Auditor | Read-only, CloudTrail access |

**SageMaker Role Manager** creates persona and execution roles from ML
activities templates (for example "Run Studio applications", "Manage
training jobs"), producing least-privilege starting points.

### Enforcing guardrails with condition keys

```json
{
  "Sid": "DenyTrainingWithoutVpcAndKms",
  "Effect": "Deny",
  "Action": ["sagemaker:CreateTrainingJob", "sagemaker:CreateProcessingJob"],
  "Resource": "*",
  "Condition": {
    "Null": {"sagemaker:VpcSubnets": "true"}
  }
},
{
  "Sid": "RequireVolumeEncryption",
  "Effect": "Deny",
  "Action": "sagemaker:CreateTrainingJob",
  "Resource": "*",
  "Condition": {"Null": {"sagemaker:VolumeKmsKey": "true"}}
}
```

Other useful keys: `sagemaker:NetworkIsolation`, `sagemaker:InterContainerTrafficEncryption`,
`sagemaker:InstanceTypes` (prevent expensive GPU types), `sagemaker:RootAccess`
(disable root in notebooks), `aws:RequestTag/Project` (require tags),
`aws:SourceVpce` (only via VPC endpoint), `aws:PrincipalOrgID` on resource
policies.

### Attribute-based access control (ABAC)

Tag principals and resources (`team=fraud`) and allow access when
`aws:PrincipalTag/team` equals `aws:ResourceTag/team`. This scales better
than one policy per project.

### IAM Access Analyzer

- **Policy validation**: grammar and security warnings (for example
  `iam:PassRole` with `*`).
- **External access findings**: resources shared outside the account or
  organisation (buckets, KMS keys, roles).
- **Unused access findings**: unused roles, permissions and keys.
- **Policy generation**: builds a policy from CloudTrail activity of a role
  over a period – a practical way to shrink a broad role.
- **Custom policy checks**: fail CI if a new policy grants more than a
  reference policy or allows specific actions.

### Bedrock credentials

Bedrock is normally called with IAM credentials (roles for applications,
temporary credentials via STS). **Amazon Bedrock API keys** exist for
quick exploration: short-term keys (valid for the console session, up to 12
hours) and long-term keys tied to an IAM user. Prefer IAM roles and
short-term credentials in production; if long-term keys are used, scope
them, set expiry, rotate them, and monitor with CloudTrail. Restrict
`bedrock:InvokeModel` to specific model/inference-profile ARNs and use
`bedrock:GuardrailIdentifier` conditions to require a guardrail.

## 5. AWS service architecture

Users federate through IAM Identity Center into persona permission sets.
Studio user profiles use execution roles created by Role Manager. SCPs in
the ML OU deny SageMaker job creation without VPC subnets and KMS keys,
deny `ml.p5` instances outside the research account, and deny disabling
CloudTrail. Buckets use resource policies restricted to the organisation
and VPC endpoints. Access Analyzer runs custom policy checks in CI and
reports unused permissions monthly.

## 6. Python implementation

A tiny least-privilege linter (the lab implements a fuller version):

```python
import json

RISKY = {"iam:PassRole", "s3:*", "sagemaker:*", "kms:*", "iam:*", "*"}

def findings(policy: dict) -> list[str]:
    out = []
    for i, st in enumerate(policy.get("Statement", [])):
        if st.get("Effect") != "Allow":
            continue
        actions = st.get("Action", [])
        actions = [actions] if isinstance(actions, str) else actions
        resources = st.get("Resource", [])
        resources = [resources] if isinstance(resources, str) else resources
        for a in actions:
            if a in RISKY or a.endswith(":*"):
                out.append(f"stmt {i}: wildcard or risky action {a}")
        if "*" in resources and any(a.startswith(("s3:", "kms:")) for a in actions):
            out.append(f"stmt {i}: data access on Resource '*'")
        if "iam:PassRole" in actions and "iam:PassedToService" not in json.dumps(st.get("Condition", {})):
            out.append(f"stmt {i}: iam:PassRole without iam:PassedToService condition")
    return out

policy = {"Version": "2012-10-17", "Statement": [
    {"Effect": "Allow", "Action": ["s3:*"], "Resource": "*"},
    {"Effect": "Allow", "Action": "iam:PassRole", "Resource": "*"}]}
print(findings(policy))
```

Validate with Access Analyzer (API call, no resources created):

```python
import boto3
aa = boto3.client("accessanalyzer")
res = aa.validate_policy(policyDocument=json.dumps(policy), policyType="IDENTITY_POLICY")
for f in res["findings"]:
    print(f["findingType"], f["issueCode"])
```

## 7. AWS CLI implementation

```bash
aws iam get-role --role-name mla-sagemaker-exec --query 'Role.AssumeRolePolicyDocument'
aws iam list-attached-role-policies --role-name mla-sagemaker-exec

aws accessanalyzer validate-policy --policy-type IDENTITY_POLICY --policy-document file://policy.json
aws accessanalyzer check-no-new-access --policy-type IDENTITY_POLICY \
  --new-policy-document file://new.json --existing-policy-document file://approved.json

# Simulate whether a role may invoke a specific endpoint
aws iam simulate-principal-policy --policy-source-arn arn:aws:iam::<acct>:role/app-role \
  --action-names sagemaker:InvokeEndpoint \
  --resource-arns arn:aws:sagemaker:us-east-1:<acct>:endpoint/churn-prod
```

## 8. Architecture diagram

```mermaid
flowchart TB
  IdC[IAM Identity Center] --> DS[Data scientist permission set]
  IdC --> MLE[ML engineer permission set]
  DS -- PassRole (condition: sagemaker) --> ER[SageMaker execution role]
  ER --> S3[(S3 curated prefix)]
  ER --> KMS[KMS key - key policy]
  ER --> ECR[ECR repo]
  App[Application role] -- InvokeEndpoint on 1 ARN --> EP[Endpoint]
  SCP[SCP: require VPC + KMS, deny p5] -.limits.-> DS
  SCP -.limits.-> MLE
  AA[IAM Access Analyzer] -.validate / unused / external.-> ER
```

## 9. Practical engineering scenario

An audit finds that the shared SageMaker execution role has
`AmazonSageMakerFullAccess` and `AmazonS3FullAccess`, and every data
scientist can pass it. The engineer uses Access Analyzer policy generation
on 90 days of CloudTrail activity to produce a scoped policy (specific
bucket prefixes, one ECR repository, the project's KMS key), creates
separate execution roles per project with ABAC tags, restricts
`iam:PassRole` to the project's roles with `iam:PassedToService`, and adds
an SCP requiring VPC subnets and volume KMS keys for jobs. A CI check with
`check-no-new-access` blocks future policy broadening without review.

## 10. Hands-on lab

`aws-ml-course lab D4-L05-LAB`:

1. Lints a set of sample policies (overly broad execution role, PassRole
   without conditions, a bucket policy open to `*`, a good scoped policy).
2. Implements a mini policy evaluator (explicit deny, allow, implicit deny,
   wildcards in actions/resources, simple conditions) and answers "can
   this principal do X?" questions.
3. Generates a least-privilege execution role policy from a simulated
   CloudTrail activity log, similar to Access Analyzer policy generation.
4. Optional AWS step: calls IAM Access Analyzer `validate-policy` on the
   generated policy (no resources created).

## 11. Common mistakes

- Attaching `AmazonSageMakerFullAccess` and `AmazonS3FullAccess` to
  production execution roles.
- `iam:PassRole` on `*`, which allows passing admin roles to services.
- Forgetting the KMS key policy: the role has `kms:Decrypt` but the key
  policy does not allow it (or vice versa).
- Using long-lived access keys or long-term Bedrock API keys in applications.
- Granting `sagemaker:InvokeEndpoint` on `*` to an app that uses one endpoint.
- Trust policies that allow any principal in the account to assume a role.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `AccessDenied ... iam:PassRole` on CreateTrainingJob | Caller can't pass the execution role | Grant PassRole on that role ARN with `iam:PassedToService` |
| Training fails reading S3 with 403 | Execution role or bucket policy, or KMS key policy | Check all three; CloudTrail shows which denied |
| Denied despite Allow | SCP, permissions boundary or explicit Deny | Use IAM policy simulator and check Organizations policies |
| Cross-account model package access fails | Missing resource policy on model package group or KMS key | Add resource policy and key grant for the other account |
| `ValidationException: VPC required` | SCP condition on `sagemaker:VpcSubnets` | Provide subnets/security groups |

## 13. Certification examination questions

**Q1.** Data scientists must be prevented from creating training jobs that
are not attached to the company's VPC. Which control is MOST effective
across all accounts?

A. A Studio lifecycle configuration
B. An SCP that denies `sagemaker:CreateTrainingJob` when `sagemaker:VpcSubnets` is null
C. A CloudWatch alarm
D. A bucket policy

<details><summary>Answer</summary>

**B.** An SCP with the SageMaker condition key enforces the rule
preventively for every principal in the accounts.
</details>

**Q2.** A team needs to replace a broad execution role with a policy that
contains only the permissions the role actually used in the last 90 days.
Which feature helps MOST?

A. IAM Access Analyzer policy generation based on CloudTrail
B. AWS Config conformance packs
C. Amazon Macie
D. AWS Trusted Advisor

<details><summary>Answer</summary>

**A.** Access Analyzer generates policies from CloudTrail activity.
</details>

**Q3.** An application must call one Bedrock model in production. Which
approach follows least privilege and credential best practice?

A. A long-term Bedrock API key embedded in the code
B. An IAM role for the application with `bedrock:InvokeModel` on that model's ARN only
C. An IAM user with `AmazonBedrockFullAccess`
D. The root user's access key

<details><summary>Answer</summary>

**B.** Roles give temporary credentials; scoping to one model ARN limits
blast radius.
</details>

## 14. Knowledge assessment

1. Why does starting a training job require `iam:PassRole`?
2. In what order does IAM evaluate an explicit deny vs an allow?
3. Give two SageMaker condition keys and what they enforce.

<details><summary>Model answers</summary>

1. The job runs with the execution role's permissions; PassRole stops a
   caller from giving a service more permissions than they should control.
2. An explicit deny anywhere overrides any allow; without an allow the
   default is implicit deny.
3. `sagemaker:VpcSubnets` (VPC attachment), `sagemaker:VolumeKmsKey`
   (volume encryption), `sagemaker:NetworkIsolation`, `sagemaker:InstanceTypes`,
   `sagemaker:RootAccess`.
</details>

Interactive: `aws-ml-course quiz D4-L05`.

## 15. Key takeaways

- Separate persona roles from execution roles; restrict `iam:PassRole`.
- Use SageMaker condition keys and SCPs to enforce VPC, KMS, isolation,
  instance types and tags.
- Resource policies + key policies are needed for cross-account access.
- Access Analyzer validates, finds external/unused access and generates
  least-privilege policies.
- Prefer IAM roles over Bedrock API keys in production; scope model ARNs.

## 16. Official documentation and references

- SageMaker execution roles: https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-roles.html
- SageMaker condition keys: https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazonsagemaker.html
- SageMaker Role Manager: https://docs.aws.amazon.com/sagemaker/latest/dg/role-manager.html
- IAM policy evaluation logic: https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_evaluation-logic.html
- IAM Access Analyzer: https://docs.aws.amazon.com/IAM/latest/UserGuide/what-is-access-analyzer.html
- Access Analyzer policy generation: https://docs.aws.amazon.com/IAM/latest/UserGuide/access-analyzer-policy-generation.html
- Bedrock API keys: https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html
- Bedrock identity-based policies: https://docs.aws.amazon.com/bedrock/latest/userguide/security_iam_id-based-policy-examples.html
