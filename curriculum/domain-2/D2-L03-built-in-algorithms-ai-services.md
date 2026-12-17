# D2-L03 · SageMaker Built-in Algorithms, AI Services, JumpStart, Bedrock, and Autopilot

> **Domain 2 · Task 2.1** · ~60 minutes · Related: `D2-L04-LAB`, Project P2
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

AWS offers a spectrum of ways to get a model: fully managed **AI services**
(no ML expertise), **Amazon Bedrock** foundation models (generative tasks),
**SageMaker Canvas/Autopilot** (AutoML), **SageMaker JumpStart** (pre-trained
models and solution templates), **built-in algorithms** (managed, optimised
implementations) and **custom training** (your code). Many exam questions are
service-selection questions: which option meets the requirement with the
least effort or cost. This lesson maps them.

## 2. Learning objectives

1. Match common use cases to AWS AI services (Comprehend, Rekognition,
   Textract, Transcribe, Translate, Polly, Lex, Personalize, Kendra, Q).
2. Name SageMaker built-in algorithms, their problem types and input formats.
3. Explain what SageMaker Autopilot and Canvas automate and what artifacts
   they produce.
4. Describe JumpStart and Bedrock and when to choose each.
5. Assess trade-offs between custom models, managed services, pre-trained
   models and FMs, including cost and interpretability (skill 2.1.4/2.1.7).

## 3. Technical foundations

**Build vs buy.** Every rung up the ladder trades control for speed:

| Option | Effort | Control | Typical cost model |
|---|---|---|---|
| AI service API | Minutes | Low (some custom models: Comprehend custom classification, Rekognition Custom Labels) | Per request/unit |
| Bedrock FM (prompting/RAG) | Hours | Medium (prompts, retrieval, guardrails, fine-tuning) | Per token or provisioned throughput |
| Canvas / Autopilot | Hours | Medium (data, objective, constraints) | Training + hosting instance time |
| JumpStart model | Hours–days | High (fine-tune, deploy on your endpoint) | Instance time |
| Built-in algorithm | Days | High (hyperparameters, features) | Instance time |
| Custom script/container | Days–weeks | Full | Instance time + engineering |

## 4. Detailed explanations

### AI services cheat sheet

| Need | Service |
|---|---|
| Sentiment, entities, key phrases, PII, custom classification of text | Amazon Comprehend (Comprehend Medical for clinical text) |
| Image/video labels, faces, moderation, custom labels | Amazon Rekognition |
| Extract text, forms and tables from documents | Amazon Textract |
| Speech-to-text | Amazon Transcribe |
| Text-to-speech | Amazon Polly |
| Translation | Amazon Translate |
| Chatbots (intents, slots) | Amazon Lex |
| Recommendations / personalised ranking | Amazon Personalize |
| Enterprise search over documents | Amazon Kendra |
| Generative AI assistant for business/dev | Amazon Q |
| Fraud detection (managed) | Amazon Fraud Detector (check availability for new customers) |
| Human review of predictions | Amazon A2I |

### SageMaker built-in algorithms

| Algorithm | Type | Notes / input |
|---|---|---|
| XGBoost | Classification, regression | CSV (label first, no header), LibSVM, Parquet, RecordIO-protobuf |
| Linear Learner | Classification, regression | RecordIO-protobuf or CSV; normalises inputs; tunes multiple models in parallel |
| Factorization Machines | Classification/regression on sparse data | RecordIO-protobuf (float32); click prediction, recommendations |
| k-NN | Classification, regression | Index-based; dimension reduction options |
| K-Means | Clustering | Web-scale variant of k-means |
| PCA | Dimensionality reduction | Regular or randomized modes |
| Random Cut Forest (RCF) | Anomaly detection | Unsupervised; streaming-friendly |
| IP Insights | Anomaly detection on IP/entity pairs | Detects unusual login IPs |
| DeepAR | Time-series forecasting | RNN across many related series; probabilistic forecasts |
| BlazingText | Word2Vec, text classification | Fast; supports GPUs |
| Object2Vec | Embeddings of pairs | Similarity/recommendation |
| Sequence-to-Sequence | Translation, summarisation | Older seq2seq (RNN/attention) |
| Neural Topic Model, LDA | Topic modeling | Unsupervised text |
| Image Classification, Object Detection, Semantic Segmentation | Computer vision | MXNet/TensorFlow variants; transfer learning |
| LightGBM, CatBoost, AutoGluon-Tabular, TabTransformer | Tabular | Available via JumpStart/built-in containers |

Built-in algorithms: you supply data in S3 and hyperparameters; SageMaker
provides an optimised, often distributed, container. No training code.

### SageMaker Autopilot and Canvas

**Autopilot** (an AutoML capability, surfaced through **SageMaker Canvas** and
APIs like `CreateAutoMLJobV2`) analyses tabular data, infers the problem type,
engineers features, tries algorithms (in *ensembling* mode with AutoGluon or
*HPO* mode with XGBoost/Linear Learner/deep learning), and ranks candidates on
an objective metric. It produces **notebooks** (data exploration, candidate
definition) for transparency, explainability reports via Clarify, and
deployable models. Also supports time-series forecasting, text and image
classification, and FM fine-tuning in Canvas. **Canvas** is the no-code UI for
analysts (import data, build, predict, share to Studio).

### SageMaker JumpStart

A hub of hundreds of pre-trained open and proprietary models (text, vision,
tabular, FMs such as Llama, Mistral, Falcon) and solution templates. You can
deploy a model to a SageMaker endpoint in your account with one click/API
call, fine-tune on your data, and keep full control of networking and
instances. Choose JumpStart when you need **model weights in your account**,
custom hosting configurations, or models not offered on Bedrock.

### Amazon Bedrock

Serverless API access to FMs from Amazon (Nova, Titan) and providers
(Anthropic, Meta, Mistral, Cohere, AI21, Stability AI, and others), with
Knowledge Bases (RAG), Agents, Guardrails, model customisation
(fine-tuning, continued pre-training, distillation), evaluations and
Custom Model Import. You do not manage infrastructure. Choose Bedrock for
generative AI with the least operational overhead (D2-L09).

### Trade-off thinking (skills 2.1.4, 2.1.7)

Ask: Is the task generic (AI service) or domain-specific (custom)? How
important is latency (small models, provisioned capacity)? Interpretability
(linear/tree + Clarify vs FM)? Cost per prediction at expected volume
(per-request APIs get expensive at very high volume; self-hosted endpoints
have fixed hourly costs)? Data residency and control (JumpStart in your VPC)?

## 5. AWS service architecture

```
                    ┌── AI services (Comprehend, Rekognition, Textract...) ── per-request APIs
Application ──────► ├── Amazon Bedrock (FMs, Knowledge Bases, Agents, Guardrails) ── serverless tokens
                    └── SageMaker endpoint ◄── model from: Autopilot/Canvas | JumpStart | built-in algorithm | custom script
                                                        training data: S3 / Feature Store
```

## 6. Python implementation

Train the built-in XGBoost algorithm with the SageMaker Python SDK:

```python
import sagemaker
from sagemaker import image_uris
from sagemaker.estimator import Estimator
from sagemaker.inputs import TrainingInput

session = sagemaker.Session()
image = image_uris.retrieve("xgboost", region=session.boto_region_name, version="1.7-1")
xgb = Estimator(image_uri=image, role=role, instance_count=1, instance_type="ml.m5.large",
                output_path=f"s3://{bucket}/models/churn/", use_spot_instances=True,
                max_run=1800, max_wait=3600)
xgb.set_hyperparameters(objective="binary:logistic", num_round=500, eta=0.1, max_depth=5,
                        subsample=0.8, eval_metric="auc", early_stopping_rounds=20)
xgb.fit({"train": TrainingInput(f"s3://{bucket}/features/churn/train/", content_type="text/csv"),
         "validation": TrainingInput(f"s3://{bucket}/features/churn/validation/", content_type="text/csv")})
```

Deploy a JumpStart model:

```python
from sagemaker.jumpstart.model import JumpStartModel
model = JumpStartModel(model_id="huggingface-text2text-flan-t5-base")
predictor = model.deploy(initial_instance_count=1, instance_type="ml.g5.xlarge")
print(predictor.predict({"inputs": "Translate to German: How are you?"}))
predictor.delete_endpoint()   # always clean up
```

Call an AI service (no training):

```python
import boto3
comprehend = boto3.client("comprehend")
print(comprehend.detect_sentiment(Text="Delivery was late again.", LanguageCode="en")["Sentiment"])
```

## 7. AWS CLI implementation

```bash
# AI services
aws rekognition detect-labels --image '{"S3Object":{"Bucket":"<bucket>","Name":"cat.jpg"}}' --max-labels 5
aws textract detect-document-text --document '{"S3Object":{"Bucket":"<bucket>","Name":"invoice.png"}}'
aws translate translate-text --text "Hello" --source-language-code en --target-language-code es

# Autopilot job status and best candidate
aws sagemaker describe-auto-ml-job-v2 --auto-ml-job-name mla-churn-automl \
  --query '{Status:AutoMLJobStatus,Best:BestCandidate.FinalAutoMLJobObjectiveMetric}'

# Bedrock: list available foundation models in your Region
aws bedrock list-foundation-models --query 'modelSummaries[].modelId' --output text | tr '\t' '\n' | head
```

## 8. Architecture diagram

```mermaid
flowchart TD
  NEED[Requirement] --> G{Generic perception/language task?}
  G -->|yes| AIS[AI service API]
  G -->|no| GEN{Generative / reasoning over text?}
  GEN -->|yes| BED[Amazon Bedrock]
  GEN -->|no| WEIGHTS{Need open model weights in your account?}
  WEIGHTS -->|yes| JS[SageMaker JumpStart]
  WEIGHTS -->|no| TAB{Tabular, want automation?}
  TAB -->|yes| AP[Canvas / Autopilot]
  TAB -->|no| BI{Supported by a built-in algorithm?}
  BI -->|yes| BUILT[Built-in algorithm]
  BI -->|no| CUSTOM[Script mode / BYO container]
```

## 9. Practical engineering scenario

An insurer wants to (a) extract fields from scanned claim forms, (b) flag
suspicious claims, (c) summarise adjuster notes. Effort is constrained.

**Choices.** (a) Amazon **Textract** AnalyzeDocument (forms/queries) with
**A2I** for low-confidence fields. (b) Tabular claims data → **Autopilot** for
a fast strong baseline, then a tuned **built-in XGBoost** model if needed; RCF
for unlabeled anomaly scoring. (c) **Bedrock** FM with a prompt template and
Guardrails for PII. No custom deep learning needed.

## 10. Hands-on lab

`D2-L04-LAB` implements a script-mode training job you can run locally and,
optionally, as a real SageMaker training job (`--aws`, cost < $0.05 with
Spot). Its README includes an alternative launcher for the built-in XGBoost
algorithm (same data formatted as label-first CSV) so you can compare
"built-in" versus "script mode".

## 11. Common mistakes

- Building a custom model when an AI service solves the problem.
- Assuming Autopilot is a black box — it generates notebooks and
  explainability reports.
- Feeding built-in XGBoost CSV with a header or label in the last column.
- Choosing JumpStart when the requirement is "no infrastructure to manage"
  (Bedrock) — or Bedrock when weights must run inside your VPC on your
  instances (JumpStart).
- Confusing Amazon Kendra (search) with Amazon Comprehend (NLP analysis).

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Built-in algorithm fails "unable to parse" | Wrong content type/format | Set `content_type`; label-first CSV without header |
| Autopilot job fails early | Target missing/too many classes/too few rows | Check dataset requirements (rows, target column) |
| `AccessDeniedException` calling a Bedrock model | Model access not enabled/IAM | Enable model access in the console; allow `bedrock:InvokeModel` |
| JumpStart deploy `ResourceLimitExceeded` | Instance quota (e.g. GPU) is 0 | Request a Service Quotas increase |

## 13. Certification examination questions

**Q1.** A company wants to extract key-value pairs from scanned insurance
forms with the LEAST development effort. Which service?

A. Amazon Rekognition
B. Amazon Textract
C. Amazon Comprehend
D. SageMaker Object Detection

<details><summary>Answer</summary>

**B.** Textract AnalyzeDocument extracts forms and tables. Rekognition detects
objects/text in images but not form structure; Comprehend analyses text;
custom object detection requires training.
</details>

**Q2.** Which SageMaker built-in algorithm is designed for unsupervised
anomaly detection?

A. Random Forest
B. Random Cut Forest
C. Linear Learner
D. DeepAR

<details><summary>Answer</summary>

**B.** Random Cut Forest detects anomalies. Random Forest is not a SageMaker
built-in algorithm (and is supervised); Linear Learner is supervised; DeepAR
forecasts.
</details>

**Q3.** A team must deploy an open-weights LLM inside its own VPC on
dedicated instances and fine-tune it. Which option fits BEST?

A. Amazon Comprehend
B. SageMaker JumpStart
C. Amazon Lex
D. SageMaker Canvas forecasting

<details><summary>Answer</summary>

**B.** JumpStart deploys and fine-tunes models on SageMaker infrastructure in
your account and VPC.
</details>

## 14. Knowledge assessment

1. Name the built-in algorithm for probabilistic forecasting across many
   related time series.
2. What artifacts does Autopilot generate besides models?
3. When is Bedrock preferable to JumpStart?

<details><summary>Model answers</summary>

1. DeepAR.
2. Data exploration and candidate definition notebooks, a leaderboard of
   candidates, and explainability/performance reports.
3. When you want serverless access to FMs with no infrastructure to manage,
   plus managed RAG, agents, guardrails and customization.
</details>

Interactive: `aws-ml-course quiz D2-L03`.

## 15. Key takeaways

- Climb the ladder only as far as needed: AI service → Bedrock → AutoML →
  JumpStart/built-in → custom.
- Know each built-in algorithm's purpose and input format (XGBoost CSV:
  label first, no header).
- Autopilot/Canvas automate tabular ML with transparency artifacts.
- JumpStart = models on your SageMaker infrastructure; Bedrock = serverless FMs.

## 16. Official documentation and references

- Built-in algorithms: https://docs.aws.amazon.com/sagemaker/latest/dg/algos.html
- SageMaker Autopilot: https://docs.aws.amazon.com/sagemaker/latest/dg/autopilot-automate-model-development.html
- SageMaker Canvas: https://docs.aws.amazon.com/sagemaker/latest/dg/canvas.html
- SageMaker JumpStart: https://docs.aws.amazon.com/sagemaker/latest/dg/studio-jumpstart.html
- Amazon Bedrock: https://docs.aws.amazon.com/bedrock/latest/userguide/what-is-bedrock.html
- Amazon Textract: https://docs.aws.amazon.com/textract/latest/dg/what-is.html
- Amazon Comprehend: https://docs.aws.amazon.com/comprehend/latest/dg/what-is.html
