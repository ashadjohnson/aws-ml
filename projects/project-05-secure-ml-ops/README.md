# P5 · Secure ML Operations - posture, CloudTrail detection, monitoring and retraining, GenAI guardrails and spend

Capstone 5 is about running the fraud platform safely for a year, not about building it. You audit the account against 21 controls, hunt through a month of CloudTrail for seven planted incidents, and operate the model through data drift and concept drift with Model Monitor-style data quality and model quality checks, CloudWatch alarms and three retraining policies, each costed. Two (C02) steps cover the GenAI assistant the fraud team uses: guardrails (denied topics, prompt-attack and content filters, PII handling, contextual grounding) and a token-spend review. Everything ends in one document, output/ops_report.md, written for a risk review. The [Advanced] steps deploy the real controls: a KMS key, a CloudTrail trail with S3 data events, metric filters and alarms, Model Monitor on the Capstone 3 endpoint, and a Bedrock guardrail.

## Architecture

```mermaid
flowchart LR
  subgraph Account
    EP[P3 endpoint\nVPC, KMS, data capture] --> CAP[(Captured requests\nS3, KMS)]
    CAP --> MM[Model Monitor\ndata quality]
    GT[(Chargeback labels\n~30 days late)] --> MQ[Model Monitor\nmodel quality]
    MM --> CW{{CloudWatch alarms}}
    MQ --> CW
    CT[CloudTrail\nmulti-region + S3 data events] --> CWL[CloudWatch Logs\nmetric filters]
    CWL --> CW
    CW --> SNS[SNS, KMS-encrypted]
    CW --> RT[Retraining policy\nP4 pipeline]
  end
  APP[GenAI assistant] --> GR[Guardrail\ntopics, prompt attack, PII, grounding]
  GR --> LLM[Bedrock model]
  LLM --> SPEND[Token spend\nper application]
  SNS --> REV[ops_report.md\nrisk review]
```

## Objectives

- Audit an ML account against 21 controls across IAM, KMS, VPC, S3, CloudTrail, CloudWatch, Model Monitor and operations
- Detect risky activity in CloudTrail (trail tampering, key deletion, public buckets, credential misuse, unapproved model approvals)
- Operate a model for 12 months with data quality and model quality monitoring, alarms and three retraining policies
- Explain why the drift alarm leads and the quality alarm lags (ground-truth delay), and price the retraining decision
- (C02) Protect a GenAI assistant with denied topics, content and prompt-attack filters, PII handling and contextual grounding
- (C02) Attribute token spend to applications, detect anomalies and size routing and prompt-caching savings
- [Advanced] Deploy KMS, CloudTrail with data events, metric filters and alarms; run Model Monitor on the P3 endpoint

## Prerequisites

- Domain 4 lessons and labs (D4-L01, D4-L03, D4-L05, D4-L07)
- Capstone P3 for the optional Model Monitor step (endpoint kept with --keep)
- Optional AWS steps: Terraform >= 1.5, uv sync --extra sagemaker, MLA_SAGEMAKER_ROLE_ARN, MLA_BUCKET; Bedrock access for the guardrail step

## Packages

`scikit-learn`, `pandas`, `numpy`, `pyyaml`, `terraform (AWS steps)`, `sagemaker and boto3 (AWS steps)`

## AWS permissions (optional AWS steps only)

- Terraform: kms:CreateKey/PutKeyPolicy/EnableKeyRotation/ScheduleKeyDeletion, cloudtrail:CreateTrail/PutEventSelectors/StartLogging, s3, logs, cloudwatch:PutMetricAlarm, sns, iam:CreateRole/PutRolePolicy/PassRole
- sagemaker:CreateProcessingJob, CreateMonitoringSchedule, DeleteMonitoringSchedule, DescribeEndpoint; iam:PassRole
- bedrock:CreateGuardrail, DeleteGuardrail, ApplyGuardrail

## Files

| File | Purpose |
|---|---|
| `config/account-insecure.yaml, account-secure.yaml` | The platform's IAM, KMS, network, S3, CloudTrail, monitoring and operations settings, before and after remediation |
| `src/posture_check.py` | 21 controls with severity, the problem and the fix |
| `src/cloudtrail_audit.py` | A month of CloudTrail records with planted incidents, 7 detection rules and first responses |
| `src/world.py` | 12 months of card traffic with data drift (online share grows) and concept drift (fraud pattern changes) |
| `src/operations_simulation.py` | Monthly data quality (PSI) and label-delayed model quality monitors, alarms, never / monthly / triggered retraining, costs and sensitivity |
| `config/guardrail_cases.yaml` | 14 conversations: normal questions, PII, denied topics, prompt attacks, insults, grounded and ungrounded answers |
| `src/genai_guardrails.py` | (C02) Local guardrail policies with Bedrock semantics; --create / --aws / --delete for a real guardrail |
| `src/token_spend.py` | (C02) Cost by application, robust anomaly detection, model routing and prompt caching savings |
| `src/ops_report.py` | Builds output/ops_report.md from all results |
| `terraform/main.tf` | KMS key with a scoped key policy, CloudTrail with S3 data events and CloudWatch Logs, 5 metric filters, 7 alarms, encrypted SNS |
| `src/deploy_aws.py, destroy_aws.py` | [AWS, billable] Terraform apply and destroy |
| `src/model_monitor_aws.py` | [AWS, billable] DefaultModelMonitor baseline and hourly schedule on the P3 endpoint; --delete |
| `validate.py` | 22 checks across posture, CloudTrail, operations, guardrails, spend and the review |

## Configuration

Retraining economics (`COST_FN`, `COST_FP`, `RETRAIN_COST`, `PSI_ALARM`, `QUALITY_DROP_ALARM`, `COOLDOWN`) are at the top of src/operations_simulation.py. Guardrail patterns and thresholds (`GROUNDING`, `RELEVANCE`) are at the top of src/genai_guardrails.py; token prices are illustrative and live in src/token_spend.py. AWS steps read `MLA_SAGEMAKER_ROLE_ARN`, `MLA_BUCKET`, `MLA_ALERT_EMAIL` (optional), `MLA_GUARDRAIL_ID` and `MLA_GUARDRAIL_VERSION` (optional).

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Posture check - insecure vs remediated account (21 controls) | `python src/posture_check.py config/account-insecure.yaml config/account-secure.yaml` | local |
| 2 | CloudTrail audit - a month of records, 7 detection rules | `python src/cloudtrail_audit.py` | local |
| 3 | 12 months of operations - monitors, alarms, three retraining policies, cost sensitivity | `python src/operations_simulation.py` | local |
| 4 | (C02) GenAI guardrails - 14 conversations through topic, content, PII and grounding policies | `python src/genai_guardrails.py` | local |
| 5 | (C02) Token spend - attribution, anomalies, routing and caching savings | `python src/token_spend.py` | local |
| 6 | Write the security and operations review (output/ops_report.md) | `python src/ops_report.py` | local |
| 7 | [Advanced] KMS key, CloudTrail with S3 data events, metric filters + alarms, encrypted SNS (Terraform) | `python src/deploy_aws.py` | AWS, billable |
| 8 | [Advanced] Model Monitor baseline + hourly data quality schedule on the P3 endpoint | `python src/model_monitor_aws.py --create` | AWS, billable |
| 9 | [Advanced] Bedrock guardrail: create it and compare ApplyGuardrail with the local results | `python src/genai_guardrails.py --create && python src/genai_guardrails.py --aws` | AWS, billable |

## Run it

```bash
aws-ml-course project P5                 # overview
aws-ml-course project run P5             # local steps
aws-ml-course project run P5 --step 2    # one step
aws-ml-course project validate P5
aws-ml-course project run P5 --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

1. **Posture.** Most findings are one-line fixes, but each closes a real path: a wildcard role turns any compromised notebook into an account takeover, and an endpoint outside the VPC sends card data over the internet. Fix every HIGH before the next release.
2. **CloudTrail.** Notice what each rule needs. Trail tampering and key deletion are single events. 'Outside the change window' needs context about your process. 'Credentials used outside the VPC' needs the vpcEndpointId field, and only shows up if S3 data events are on.
3. **Operating through drift.** The drift alarm fires in month 6 when online traffic passes ~50%. The quality alarm fires in month 7 because chargebacks take a month to arrive, and by then losses have already risen. Retraining on the last two labelled months recovers by month 9.
4. **The retraining decision is economic.** At $250 a retrain, retraining every month is cheapest. Once you count review, release and risk (~$2,000), alarm-triggered retraining wins. Neither answer is always right.
5. **Guardrails are layers.** Topics, PII and grounding all work on the test set, and the obfuscated injection still gets through. A managed PROMPT_ATTACK classifier, input normalisation, and tools that cannot approve payments are what stop it.
6. **Spend.** Most of the bill is one application on the large model. Route it to the small model only if its evaluation suite (Capstone 4's prompt regression) still passes.

## Expected output

Posture: insecure account 2/21 (7 high, 9 medium, 3 low); remediated 21/21.
CloudTrail: ~1,700 records, 7 findings (3 critical, 3 high, 1 medium), no false positives.
Operations: never ~$256k, monthly ~$169k, triggered ~$184k at $250 per retrain; triggered becomes cheapest from ~$2,000 per retrain.
Drift alarm in month 6, quality alarm in month 7 (labels arrive a month late).
Guardrails: 13/14 correct, 0 false blocks; the obfuscated prompt injection gets through (the lesson).
Token spend: ~$1,014/month; day-21 spike detected; ~$820/month of savings identified.

## Validation

`aws-ml-course project validate P5` runs `python validate.py`, which checks:

- the insecure account has high-severity findings and the remediated one passes every control across 7+ services
- all 7 planted CloudTrail incidents are found with no false positives, each with a first response
- never retraining costs most; drift and quality alarms both fire, drift first; the cheapest policy depends on retrain cost
- guardrails produce no false blocks, anonymise card numbers, and block only the ungrounded answer; the CreateGuardrail request covers all four policy types
- the token spike on day 21 is detected and the savings plan covers more than half the spend; the review document has every section

## Exercises

1. Add a control for SageMaker notebook instances with root access and direct internet access, and a CloudTrail rule for CreatePresignedNotebookInstanceUrl outside office hours.
2. Change `QUALITY_DROP_ALARM` to 0.15 and `PSI_ALARM` to 0.3. Which alarm now fires first, and what does it cost?
3. Make the obfuscated injection case pass by normalising leetspeak before matching. Then write a new case that still gets through.
4. Extend token_spend.py with a per-application monthly budget and report which application would breach it, and on which day.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Endpoint mla-academy-p3-fraud not found` (Model Monitor step) | Run Capstone 3's AWS step with `--keep`, and delete the endpoint when you are done. |
| CloudTrail apply fails on the bucket policy | Re-run deploy_aws.py: the policy and trail are created in order, but S3 can take a moment to accept the policy. |
| Alarms stay INSUFFICIENT_DATA | Endpoint alarms only get data while the P3 endpoint exists; security alarms treat missing data as OK. |
| `AccessDeniedException` from Bedrock | Your account needs access to Bedrock in the region; guardrails do not need model access, but ApplyGuardrail needs bedrock:ApplyGuardrail. |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course project run P5 --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course project cleanup P5         # local: python -m aws_ml_course.labkit clean terraform/.terraform terraform/terraform.tfstate terraform/terraform.tfstate.backup terraform/.terraform.lock.hcl
aws-ml-course project cleanup P5 --aws   # AWS: deletes what the AWS steps created (type 'delete')
```

**Cost:** Steps 1 to 6 are free and local. The Terraform stack costs about $1 to $3 a month while it exists (KMS key, alarms, a second trail if you already have one), so destroy it when done. Model Monitor costs about $0.03 per hourly run (about $22 a month) until you run `python src/model_monitor_aws.py --delete`. The guardrail costs nothing until applied; the 14 ApplyGuardrail calls cost about $0.01. The KMS key is deleted 7 days after destroy.
