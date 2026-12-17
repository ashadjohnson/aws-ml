# D4-L05-LAB · Least privilege for ML roles - lint policies, evaluate access decisions, generate a policy from CloudTrail

Most ML security questions on the exam come down to IAM: what the SageMaker execution role may do, who may pass it, what a bucket policy exposes, and which policy wins when they disagree. This lab works with real policy JSON entirely offline: a linter for the common mistakes, an evaluator that answers access questions the way IAM does, and a generator that turns CloudTrail activity into a least-privilege policy. The optional AWS step asks IAM Access Analyzer for a second opinion and creates nothing.

## Objectives

- Recognize over-broad SageMaker execution roles, unconditioned iam:PassRole, public bucket policies and Allow + NotAction
- Apply the evaluation order explicit deny > allow > implicit deny, including permission boundaries and resource policies
- Use conditions (iam:PassedToService, s3:x-amz-server-side-encryption) to narrow access
- Generate a least-privilege policy from CloudTrail activity and review what generation cannot infer
- Optionally validate policies with IAM Access Analyzer

## Prerequisites

- Lesson D4-L05 (and D4-L06 for KMS)

## Packages

`pyyaml`, `boto3 (optional AWS step)`

## AWS permissions (optional AWS steps only)

- access-analyzer:ValidatePolicy (read-only)

## Files

| File | Purpose |
|---|---|
| `policies/broad-execution-role.json` | The role most teams start with: sagemaker:*, s3:*, PassRole on *, KMS on every key |
| `policies/passrole-no-condition.json` | Scoped, but PassRole lacks iam:PassedToService |
| `policies/bucket-policy-public.json` | Principal * without a condition, and Allow + NotAction |
| `policies/scoped-execution-role.json` | A least-privilege training role with conditions and a Deny for unencrypted uploads |
| `policies/permission-boundary.json` | A boundary that caps what any ML role can do and forbids deleting model packages |
| `questions.yaml` | Ten access questions with expected decisions |
| `src/policy_lint.py` | Linter with ERROR / WARNING / INFO findings |
| `src/evaluator.py` | Explicit deny > allow > implicit deny, boundaries, resource policies, condition operators |
| `src/generate_policy.py` | Simulated CloudTrail -> grouped actions -> prefix-collapsed resources -> policy |
| `src/access_analyzer_aws.py` | [AWS, read-only] ValidatePolicy on three policies |
| `validate.py` | Checks lint results, evaluator answers and the generated policy |

## Configuration

Add your own questions to `questions.yaml` (identity, optional boundary or resource_policy, request with action/resource/context, expected). Lint any policy with `uv run python src/policy_lint.py path/to/policy.json`.

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Lint four sample policies | `python src/policy_lint.py policies/broad-execution-role.json policies/passrole-no-condition.json policies/bucket-policy-public.json policies/scoped-execution-role.json` | local |
| 2 | Answer ten "can this principal do X?" questions with the evaluator | `python src/evaluator.py` | local |
| 3 | Generate a least-privilege policy from 30 days of simulated CloudTrail | `python src/generate_policy.py` | local |
| 4 | Validate policies with IAM Access Analyzer (read-only) | `python src/access_analyzer_aws.py` | AWS |

## Run it

```bash
aws-ml-course lab D4-L05-LAB                 # overview
aws-ml-course lab run D4-L05-LAB             # local steps
aws-ml-course lab run D4-L05-LAB --step 2    # one step
aws-ml-course lab validate D4-L05-LAB
aws-ml-course lab run D4-L05-LAB --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

1. **Lint.** The broad role fails on wildcard actions and on PassRole for `*`, which lets anyone who can create a training job hand it an admin role. The public bucket policy grants anonymous reads; `NotAction` with Allow silently grants every future S3 action.
2. **Evaluate.** q3 shows an explicit Deny beating an Allow in the same policy (no SSE-KMS header, no upload). q5 shows a condition narrowing PassRole to SageMaker. q6 to q8 show a permission boundary: it never grants anything, it only caps the identity policy, and its Deny is final. q9 shows that a resource policy alone can allow access.
3. **Generate.** 230 events over 30 days collapse to 8 actions. Object ARNs collapse to `curated/churn/*` and `churn/*` prefixes. The generator adds the PassRole condition it cannot see in CloudTrail; that review step is what Access Analyzer's policy generation also expects of you.

Exam angles: SageMaker execution role vs the caller's role; iam:PassRole with iam:PassedToService; permission boundaries vs SCPs; bucket policies with aws:SourceVpce / aws:SecureTransport; Access Analyzer for policy validation, generation and external-access findings.

## Expected output

Lint: broad-execution-role 6 errors, bucket-policy-public 2 errors + TLS info, passrole-no-condition 1 warning, scoped-execution-role clean.
Evaluator: 10/10 decisions as expected (including an explicit deny from the boundary and an implicit deny outside it).
Generated policy: the 8 actions actually used (6 generated statements) plus a conditioned PassRole statement, no wildcard actions, prefix-scoped S3 resources, PassRole with iam:PassedToService.

## Validation

`aws-ml-course lab validate D4-L05-LAB` runs `python validate.py`, which checks:

- The broad role, public bucket policy and NotAction statement are flagged; the scoped role is clean
- All ten evaluator decisions match the expected answers, including a boundary deny
- The generated policy has no wildcard actions and passes the linter
- The simulated CloudTrail log exists

## Exercises

1. Add a question: can the scoped role call `s3:GetObject` on `curated/churn/` through an S3 access point ARN? Predict, then run.
2. Add an SCP-style Deny for every region except us-east-1 (condition aws:RequestedRegion) and extend the evaluator to apply it.
3. Fix `bucket-policy-public.json` so only requests through VPC endpoint vpce-1a2b3c4d can read, and add a TLS-only Deny. Rerun the linter.
4. Change the CloudTrail simulation to include a monthly `s3:DeleteObject` cleanup. Should the generated policy include it?

## Troubleshooting

| Problem | Fix |
|---|---|
| A decision differs from what you expected | Read the reason column; check action case (actions are case-insensitive, resources are not) and condition key names |
| `unsupported` condition operator | The evaluator supports StringEquals/NotEquals/Like/NotLike, Bool, ArnLike and Null |
| AccessDeniedException from Access Analyzer | Your credentials need access-analyzer:ValidatePolicy |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D4-L05-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D4-L05-LAB         # local: python -m aws_ml_course.labkit clean
```

**Cost:** Free. The optional AWS step only calls ValidatePolicy, which creates nothing and has no charge.
