# D1-L07 · Data Labeling with SageMaker Ground Truth and Amazon A2I

> **Domain 1 · Task 1.2** · ~45 minutes · Related: Project P1, D2-L10 (human evaluation)
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

Supervised learning needs labels, and labels are expensive. AWS offers
**Amazon SageMaker Ground Truth** (managed labeling workflows with human
workforces and optional automated labeling), **Ground Truth Plus** (fully
managed labeling service run by AWS-managed experts), **Amazon Mechanical
Turk** (public crowd workforce), and **Amazon Augmented AI (A2I)** (human
review loops for low-confidence *predictions* in production). This lesson
covers how to choose a workforce, design labeling jobs for quality, and
control cost.

## 2. Learning objectives

1. Describe a Ground Truth labeling job: input manifest, task type, worker UI
   template, workforce, output manifest.
2. Choose between private, vendor and Mechanical Turk workforces based on data
   sensitivity, skill and cost.
3. Improve label quality with annotation consolidation, gold-standard
   questions and audits; reduce cost with automated data labeling (active
   learning).
4. Use A2I to route low-confidence predictions to human reviewers.
5. Recognise when weak supervision, transfer learning or FMs reduce labeling
   needs **[Advanced]**.

## 3. Technical foundations

**Label noise** directly caps model accuracy: if 10% of training labels are
wrong, the model learns contradictory signals, and evaluation on noisy test
labels misreports performance. Quality controls:

- **Redundancy + consolidation:** send each item to N workers (for example 3)
  and combine answers (majority vote, or Ground Truth's probabilistic
  consolidation that weights workers by estimated accuracy).
- **Inter-annotator agreement:** Cohen's/Fleiss' kappa measure agreement
  beyond chance; low agreement signals ambiguous instructions.
- **Gold questions / audits:** items with known answers to score workers.
- **Clear instructions** with positive and negative examples.

**Active learning (automated data labeling).** Ground Truth trains a model on
human-labeled items; items the model labels with high confidence are
auto-labeled, uncertain items go to humans; repeat. Typically worthwhile on
large datasets (Ground Truth recommends thousands of items) and supported for
built-in task types such as image classification, object detection, semantic
segmentation and text classification.

## 4. Detailed explanations

### Ground Truth job anatomy

1. **Input manifest** (JSON Lines in S3), one object per item:
   `{"source-ref": "s3://bucket/images/0001.jpg"}` or `{"source": "text..."}`.
2. **Task type:** built-in templates (image classification, bounding box,
   semantic segmentation, text classification, named entity recognition,
   video/3D point cloud) or a **custom template** (HTML/Liquid with Crowd
   HTML Elements) with **pre- and post-annotation Lambda functions**.
3. **Workforce:**
   - **Private** (your employees/contractors via Cognito/OIDC) — sensitive or
     expert data (medical, legal, PII).
   - **Vendor** (AWS Marketplace vendors under NDA) — scale with confidentiality.
   - **Mechanical Turk** (public) — cheapest, fastest; **never for
     confidential or PII data**.
4. **Output manifest:** the input lines plus label attributes and metadata
   (confidence, worker IDs, timestamps), ready for training channels
   (augmented manifest input with Pipe mode for built-in algorithms).

### Ground Truth Plus

You upload data and requirements; AWS-managed expert workforce and project
managers run the program. Choose it when you want labels as a service with
the least operational effort.

### Amazon Augmented AI (A2I)

A2I adds **human review loops** to *inference*: define a **flow definition**
(workforce, UI template, activation conditions such as confidence < 0.8),
then call `StartHumanLoop` from your application. Built-in integrations exist
for Amazon Textract (forms) and Amazon Rekognition (content moderation);
custom loops work with any model. Reviewed results feed back as new training
labels — closing the loop.

### Cost levers

- Fewer workers per item for easy tasks; more for ambiguous ones.
- Automated labeling for large homogeneous datasets.
- Pre-labeling with a model (pre-annotation Lambda) so humans verify instead
  of draw from scratch.
- Label a stratified sample first; measure learning curves before labeling
  everything.

## 5. AWS service architecture

```
S3 raw images ─► input.manifest ─► Ground Truth labeling job ─────────► S3 output.manifest ─► Training
                                     │ workforce (private/vendor/MTurk)
                                     │ pre/post-annotation Lambdas
                                     └ automated labeling (active learning model)
Production: model ─► confidence < 0.8? ─► A2I human loop (private workforce) ─► S3 reviewed results ─► retraining
```

IAM: the labeling job execution role needs S3 read/write on manifests and
outputs, `lambda:InvokeFunction` for custom Lambdas, and (for automated
labeling) permissions to run SageMaker training/inference on your behalf.

## 6. Python implementation

Build an input manifest and start a text-classification labeling job:

```python
import json, boto3

s3 = boto3.client("s3")
lines = [json.dumps({"source": text}) for text in support_ticket_texts]
s3.put_object(Bucket=bucket, Key="labeling/tickets.manifest", Body="\n".join(lines).encode())

sm = boto3.client("sagemaker")
sm.create_labeling_job(
    LabelingJobName="mla-ticket-intent-001",
    LabelAttributeName="intent",
    InputConfig={"DataSource": {"S3DataSource": {"ManifestS3Uri": f"s3://{bucket}/labeling/tickets.manifest"}},
                 "DataAttributes": {"ContentClassifiers": ["FreeOfPersonallyIdentifiableInformation"]}},
    OutputConfig={"S3OutputPath": f"s3://{bucket}/labeling/output/"},
    RoleArn=role_arn,
    LabelCategoryConfigS3Uri=f"s3://{bucket}/labeling/categories.json",
    HumanTaskConfig={
        "WorkteamArn": private_workteam_arn,
        "UiConfig": {"HumanTaskUiArn": f"arn:aws:sagemaker:{region}:394669845002:human-task-ui/TextMultiClass"},
        "PreHumanTaskLambdaArn": pre_lambda_arn,   # region-specific built-in ARN for TextMultiClass
        "AnnotationConsolidationConfig": {"AnnotationConsolidationLambdaArn": consolidation_lambda_arn},
        "TaskTitle": "Classify support ticket intent",
        "TaskDescription": "Choose the single best intent for each ticket",
        "NumberOfHumanWorkersPerDataObject": 3,
        "TaskTimeLimitInSeconds": 300,
    },
)
```

The built-in pre/consolidation Lambda ARNs are region-specific and listed in
the Ground Truth documentation; the code above shows where they plug in.

Measuring agreement on consolidated output (local):

```python
from sklearn.metrics import cohen_kappa_score
kappa = cohen_kappa_score(worker_a_labels, worker_b_labels)  # > 0.8 strong, < 0.6 review instructions
```

## 7. AWS CLI implementation

```bash
aws sagemaker list-labeling-jobs --status-equals InProgress
aws sagemaker describe-labeling-job --labeling-job-name mla-ticket-intent-001 \
  --query '{Status:LabelingJobStatus,Counters:LabelCounters,Output:LabelingJobOutput}'
aws sagemaker list-workteams
# Stop a job to stop spend
aws sagemaker stop-labeling-job --labeling-job-name mla-ticket-intent-001

# A2I human review loops
aws sagemaker list-flow-definitions
aws sagemaker-a2i-runtime list-human-loops --flow-definition-arn <arn> --sort-order Descending
```

## 8. Architecture diagram

```mermaid
flowchart LR
  RAW[(S3 unlabeled data)] --> MAN[Input manifest]
  MAN --> GT[Ground Truth job]
  GT -->|confident| AUTO[Automated labels]
  GT -->|uncertain| HUM[Human workers<br/>private / vendor / MTurk]
  HUM --> CONS[Consolidation<br/>majority / weighted]
  AUTO --> OUT[(Output manifest)]
  CONS --> OUT --> TRAIN[Training]
  TRAIN --> EP[Endpoint]
  EP -->|low confidence| A2I[A2I human loop] --> FEED[(Reviewed labels)] --> TRAIN
```

## 9. Practical engineering scenario

A hospital wants to classify radiology reports (containing PHI) into 12
categories. 200,000 unlabeled reports exist; radiologists' time is scarce.

**Design.** Private workforce of credentialed staff (never Mechanical Turk for
PHI); VPC and KMS-encrypted buckets. Label a stratified 3,000-report sample
with 2 workers each plus adjudication for disagreements; measure kappa.
Enable automated labeling or train an initial classifier and use
pre-annotation so experts verify rather than label from scratch. In
production, route predictions with confidence < 0.85 through **A2I** for
radiologist review and add reviewed items to the training set monthly.

## 10. Hands-on lab

Labeling requires a human workforce, so the course provides a local
simulation inside **Project P1** (`projects/project-01-data-engineering/src/label_quality.py`):

1. Simulate three annotators with different error rates on a labeled sample.
2. Consolidate by majority vote and by accuracy-weighted vote; compare
   accuracy against ground truth.
3. Compute pairwise Cohen's kappa and identify the unreliable annotator.

Run it with `aws-ml-course project run P1 --step 4`.

## 11. Common mistakes

- Sending sensitive data to the public Mechanical Turk workforce.
- One worker per item for subjective tasks, with no consolidation or audits.
- Vague instructions producing low agreement.
- Using automated labeling on small datasets where it cannot help.
- Treating A2I as a *training-data* labeling tool only — it is designed for
  human review of production predictions.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Job fails at start | Manifest malformed (not JSON Lines, wrong key) | Validate each line has `source-ref` or `source` |
| Workers see blank tasks | Role can't read S3 objects / CORS for images | Grant `s3:GetObject`; set bucket CORS for the labeling portal |
| Low label quality | Ambiguous instructions, too few workers | Improve instructions with examples; increase workers; add audits |
| Costs higher than expected | Many workers per item, long task time | Reduce redundancy on easy items; enable automated labeling |

## 13. Certification examination questions

**Q1.** A company must label 500,000 images of products. Data is not
sensitive. Which approach MINIMISES labeling cost?

A. Private workforce labeling all images.
B. Ground Truth with automated data labeling and a Mechanical Turk workforce.
C. Amazon A2I human loops for every image.
D. Rekognition Custom Labels without labels.

<details><summary>Answer</summary>

**B.** Automated labeling auto-labels confident items and the public workforce
is lowest cost for non-sensitive data. A is costlier; A2I (C) reviews
predictions; Custom Labels (D) still needs labeled data.
</details>

**Q2.** An insurance company uses an ML model to extract fields from claim
forms. Extractions with low confidence must be reviewed by employees before
processing. Which service fits BEST?

A. SageMaker Ground Truth
B. Amazon Augmented AI (A2I)
C. Amazon Mechanical Turk
D. SageMaker Clarify

<details><summary>Answer</summary>

**B.** A2I provides human review loops triggered by conditions such as low
confidence, with built-in Textract integration. Ground Truth (A) labels
training data; MTurk (C) is unsuitable for sensitive data; Clarify (D) is for
bias/explainability.
</details>

**Q3.** Which practices improve label quality? (Choose 2.)

A. Multiple workers per item with annotation consolidation
B. Reducing task time limits to speed up workers
C. Clear instructions with examples of correct and incorrect labels
D. Using a single expert for all items
E. Removing gold-standard questions

<details><summary>Answer</summary>

**A and C.** Redundancy + consolidation and clear instructions improve
quality. Shorter limits (B) hurt quality; a single labeler (D) has no
cross-check; gold questions (E) are a quality control.
</details>

## 14. Knowledge assessment

1. What three workforce types does Ground Truth support and when is each
   appropriate?
2. How does automated data labeling decide what humans label?
3. Where does A2I fit in the ML lifecycle?

<details><summary>Model answers</summary>

1. Private (sensitive/expert data), vendor (scale under confidentiality
   agreements), Mechanical Turk (non-sensitive, lowest cost).
2. It trains a model on human labels, auto-labels items above a confidence
   threshold, and sends uncertain items to humans iteratively.
3. Inference/production: human review of low-confidence or sampled
   predictions, with results fed back for retraining.
</details>

Interactive: `aws-ml-course quiz D1-L07`.

## 15. Key takeaways

- Ground Truth = labeling jobs; Ground Truth Plus = labeling as a managed
  service; A2I = human review of predictions; MTurk = public crowd.
- Never send sensitive data to the public workforce.
- Quality via redundancy, consolidation, instructions, audits, agreement.
- Automated labeling and pre-annotation cut cost on large datasets.

## 16. Official documentation and references

- SageMaker Ground Truth: https://docs.aws.amazon.com/sagemaker/latest/dg/sms.html
- Automated data labeling: https://docs.aws.amazon.com/sagemaker/latest/dg/sms-automated-labeling.html
- Workforces: https://docs.aws.amazon.com/sagemaker/latest/dg/sms-workforce-management.html
- Annotation consolidation: https://docs.aws.amazon.com/sagemaker/latest/dg/sms-annotation-consolidation.html
- Amazon Augmented AI: https://docs.aws.amazon.com/sagemaker/latest/dg/a2i-use-augmented-ai-a2i-human-review-loops.html
- Ground Truth Plus: https://docs.aws.amazon.com/sagemaker/latest/dg/gtp.html
