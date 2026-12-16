# D2-L01 · Framing ML Problems: Supervised, Unsupervised, Classification, Regression, Clustering

> **Domain 2 · Task 2.1 Choose appropriate modeling approaches** · ~60 minutes · Related lab: `D2-L02-LAB`
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

Before choosing an algorithm or an AWS service, an ML engineer must translate
a business question into an ML problem type — or decide that ML is not the
right tool. This lesson covers supervised vs unsupervised learning,
classification vs regression vs clustering, other common framings (ranking,
recommendation, forecasting, anomaly detection), and how to assess
feasibility, success metrics and baselines.

## 2. Learning objectives

1. Classify a business problem as supervised (classification, regression),
   unsupervised (clustering, dimensionality reduction, anomaly detection),
   or another framing (forecasting, recommendation, ranking, generative).
2. Define a measurable ML objective, a business metric and a baseline.
3. Assess feasibility: data availability, label availability, latency,
   interpretability, cost, and whether a rule or AI service is enough.
4. Explain the bias–variance trade-off at a conceptual level.
5. Map problem framings to candidate algorithms and AWS services.

## 3. Technical foundations

**Supervised learning** learns a mapping `f(x) → y` from labelled examples.
- **Classification:** `y` is a category. Binary (churn yes/no), multiclass
  (product category), multilabel (several tags at once).
- **Regression:** `y` is a continuous number (price, demand, time to
  failure).

**Unsupervised learning** finds structure without labels.
- **Clustering:** group similar items (customer segments) — k-means,
  hierarchical, DBSCAN.
- **Dimensionality reduction:** compress features (PCA, autoencoders, t-SNE
  for visualisation).
- **Anomaly detection:** find rare unusual points (Isolation Forest, Random
  Cut Forest).

**Semi-supervised** uses few labels plus many unlabelled examples;
**self-supervised** creates labels from the data itself (next-token
prediction — the basis of foundation models); **reinforcement learning**
learns actions from rewards (rare on this exam).

**Bias–variance trade-off.** A model's error decomposes into *bias* (too
simple to capture the pattern → underfitting), *variance* (too sensitive to
the particular training sample → overfitting) and irreducible noise. More
complex models lower bias and raise variance; regularisation, more data and
ensembling control variance (details in D2-L05).

## 4. Detailed explanations

### From business question to ML framing

| Business question | Framing | Label | Example algorithms | AWS options |
|---|---|---|---|---|
| Will this customer cancel next month? | Binary classification | churned (0/1) | Logistic regression, XGBoost | SageMaker built-in XGBoost, Autopilot, Canvas |
| How many units will we sell per store next week? | Time-series forecasting (regression over time) | units | DeepAR, ARIMA/ETS, gradient boosting with lags | SageMaker DeepAR, SageMaker Canvas forecasting |
| What is this house worth? | Regression | price | Linear regression, XGBoost | Linear Learner, XGBoost |
| Which customers are similar? | Clustering | none | k-means | SageMaker k-means |
| Is this transaction unusual? | Anomaly detection (or classification if labelled) | optional | Random Cut Forest, Isolation Forest | RCF built-in, Amazon Fraud Detector* |
| Which products to show this user? | Recommendation / ranking | interactions | Factorization machines, two-tower NNs | Amazon Personalize, Factorization Machines |
| What does this document say / summarise it? | NLP / generative | varies | Transformers, FMs | Amazon Comprehend, Amazon Bedrock |
| What objects are in this image? | Computer vision | boxes/classes | CNNs, ViTs | Amazon Rekognition, built-in object detection |

\*Check current availability of individual AI services; AWS occasionally
retires or closes services to new customers. The exam lists in-scope
services in its guide.

### Feasibility checklist

1. **Is ML necessary?** If a deterministic rule achieves the goal (e.g.
   "flag orders over $10,000"), use the rule.
2. **Is there a pre-built AI service?** Text sentiment → Comprehend;
   OCR → Textract; speech-to-text → Transcribe; translation → Translate;
   image moderation → Rekognition. Lower effort, no ML ops.
3. **Data:** enough relevant examples? Labels available or obtainable
   (D1-L07)? Features available at prediction time?
4. **Constraints:** latency (real-time vs batch), interpretability
   (regulated decisions), cost, privacy.
5. **Success criteria:** an ML metric (AUC, RMSE) *and* a business metric
   (retained revenue), plus a **baseline** to beat.

### Baselines

Always establish a trivial baseline: majority class for classification, mean
or last-value for regression/forecasting, a simple rule, or the current
process. A model must beat the baseline by a margin that justifies its cost.

### Interpretability vs accuracy

Linear/logistic models and shallow trees are directly interpretable;
ensembles and neural networks need post-hoc explanation (SHAP via Clarify,
D2-L08). Regulated domains (lending, insurance) may require explanations for
individual decisions.

## 5. AWS service architecture

The decision ladder from least to most effort:

```
AI services (Comprehend, Rekognition, Textract, Transcribe, Translate, Personalize)
   ↓ need customisation / different task
Amazon Bedrock foundation models (prompting, RAG, fine-tuning)   ← GenAI tasks
   ↓ tabular/time-series/custom predictive ML
SageMaker Canvas / Autopilot (AutoML, no or low code)
   ↓ need control over algorithm & features
SageMaker built-in algorithms or JumpStart models
   ↓ need custom architecture/framework
SageMaker training with your own script (script mode) or container
```

## 6. Python implementation

Baselines and problem-type detection with scikit-learn:

```python
import numpy as np, pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import roc_auc_score, mean_absolute_error

def infer_problem_type(y: pd.Series) -> str:
    if y.dtype.kind in "fc" and y.nunique() > 20:
        return "regression"
    return "binary-classification" if y.nunique() == 2 else "multiclass-classification"

problem = infer_problem_type(y_train)
if problem == "regression":
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    print("baseline MAE", mean_absolute_error(y_val, baseline.predict(X_val)))
else:
    baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)
    print("baseline AUC", roc_auc_score(y_val, baseline.predict_proba(X_val)[:, 1]))  # 0.5
```

Clustering customers (unsupervised) and choosing k with the silhouette score:

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

Xs = StandardScaler().fit_transform(customers[["tenure_months", "usage_hours", "monthly_fee"]])
for k in range(2, 8):
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Xs)
    print(k, round(silhouette_score(Xs, labels), 3))   # pick the k with the highest score / elbow
```

`problem_type` mirrors what SageMaker Autopilot infers automatically
(`BinaryClassification`, `MulticlassClassification`, `Regression`), which
you can override.

## 7. AWS CLI implementation

```bash
# Discover built-in algorithm images for your Region (example: XGBoost)
aws sagemaker list-algorithms --max-results 5   # Marketplace/your own algorithms
# Pre-built AI service for a framing that needs no training: sentiment
aws comprehend detect-sentiment --language-code en --text "The upgrade was painless and fast."
# Autopilot (AutoML) job with explicit problem type and objective
aws sagemaker create-auto-ml-job-v2 --auto-ml-job-name mla-churn-automl \
  --auto-ml-job-input-data-config '[{"ChannelType":"training","ContentType":"text/csv;header=present",
     "DataSource":{"S3DataSource":{"S3DataType":"S3Prefix","S3Uri":"s3://<bucket>/features/churn/train/"}}}]' \
  --output-data-config S3OutputPath=s3://<bucket>/automl/ \
  --auto-ml-problem-type-config '{"TabularJobConfig":{"TargetAttributeName":"churned","ProblemType":"BinaryClassification"}}' \
  --auto-ml-job-objective MetricName=AUC --role-arn arn:aws:iam::<acct>:role/mla-academy-sagemaker
```

## 8. Architecture diagram

```mermaid
flowchart TD
  Q[Business question] --> R{Deterministic rule enough?}
  R -->|yes| RULE[Implement rule]
  R -->|no| AI{Pre-built AI service fits?}
  AI -->|yes| SVC[Comprehend / Rekognition / Textract / Personalize]
  AI -->|no| GEN{Generative / language task?}
  GEN -->|yes| BR[Amazon Bedrock FM + prompt / RAG]
  GEN -->|no| LAB{Labels available?}
  LAB -->|yes| SUP[Supervised: classification / regression]
  LAB -->|no| UNS[Unsupervised: clustering / anomaly detection<br/>or obtain labels with Ground Truth]
  SUP --> AUTO[Canvas / Autopilot or built-in algorithms or script mode]
```

## 9. Practical engineering scenario

A retailer asks for "AI to reduce returns". Interviewing stakeholders
uncovers three distinct problems: (1) predict which orders are likely to be
returned (binary classification, label from returns history, decision at
checkout — real-time); (2) group return reasons from free-text comments
(Comprehend topic modeling or clustering of embeddings — batch); (3) estimate
next month's return volume per warehouse (forecasting). Each gets its own
baseline (current return rate, keyword rules, last-year-same-month) and
metric (PR-AUC and dollars saved; topic coherence reviewed by humans; MAPE).

## 10. Hands-on lab

`D2-L02-LAB` starts by inferring the problem type for three datasets
(churn → binary classification, house prices → regression, sensors →
anomaly detection), computing baselines, and then comparing algorithms.

## 11. Common mistakes

- Using ML where a rule or an existing AI service suffices.
- Framing forecasting as plain regression with a random split.
- Treating ordinal targets (1–5 ratings) carelessly (classification ignores
  order; regression may predict 3.7 — choose deliberately).
- No baseline, so "85% accuracy" is meaningless (the majority class may be
  90%).
- Optimising an ML metric that doesn't match the business goal.

## 12. Troubleshooting

| Symptom | Likely framing problem | Fix |
|---|---|---|
| Model barely beats baseline | Weak features or wrong framing | Revisit the label definition and available signals |
| Stakeholders reject accurate model | Metric misaligned with business cost | Define cost-weighted metric, threshold by business value |
| Cannot obtain labels | Supervised framing infeasible | Unsupervised/anomaly detection, weak labels, Ground Truth |
| Predictions unusable at decision time | Features unavailable in real time | Reframe as batch, or engineer real-time features |

## 13. Certification examination questions

**Q1.** A company wants to group its customers into segments for marketing
campaigns. No segment labels exist. Which approach is MOST appropriate?

A. XGBoost binary classification
B. k-means clustering
C. Linear regression
D. Amazon Translate

<details><summary>Answer</summary>

**B.** Segmentation without labels is clustering. A and C require labels;
Translate is unrelated.
</details>

**Q2.** A support team wants to detect the sentiment of customer emails as
quickly as possible with no ML expertise. What should they use?

A. Train a BlazingText model.
B. Amazon Comprehend sentiment analysis.
C. SageMaker k-means.
D. Fine-tune an FM on Amazon Bedrock.

<details><summary>Answer</summary>

**B.** A pre-built AI service requires no training. A and D require more effort;
k-means (C) is unsupervised clustering.
</details>

**Q3.** Predicting the number of days until a machine fails is which type of
problem?

A. Binary classification
B. Regression
C. Clustering
D. Dimensionality reduction

<details><summary>Answer</summary>

**B.** The target is a continuous quantity. (It could be reframed as
"fails within 7 days?" — binary classification — if that matches the
decision.)
</details>

## 14. Knowledge assessment

1. Give one example each of multiclass and multilabel classification.
2. What is a baseline and why is it required?
3. What does high variance look like in practice?

<details><summary>Model answers</summary>

1. Multiclass: assign one product category; multilabel: tag an article with
   several topics.
2. The simplest reasonable predictor (majority class, mean, rule, current
   process); it shows whether the model adds value.
3. Very good training performance but much worse validation performance;
   results change a lot with different training samples (overfitting).
</details>

Interactive: `aws-ml-course quiz D2-L01`.

## 15. Key takeaways

- Labels → supervised (classification for categories, regression for
  numbers); no labels → clustering/anomaly detection/dimensionality reduction.
- Prefer rules or AI services before custom ML; Bedrock for generative tasks.
- Define ML metric, business metric and baseline up front.
- Bias–variance: underfitting vs overfitting frames every modelling choice.

## 16. Official documentation and references

- ML Lens - ML problem framing: https://docs.aws.amazon.com/wellarchitected/latest/machine-learning-lens/ml-problem-framing.html
- SageMaker built-in algorithms by problem type: https://docs.aws.amazon.com/sagemaker/latest/dg/algos.html
- SageMaker Autopilot problem types: https://docs.aws.amazon.com/sagemaker/latest/dg/autopilot-datasets-problem-types.html
- AWS AI services overview: https://docs.aws.amazon.com/whitepapers/latest/aws-overview/machine-learning.html
- k-means algorithm: https://docs.aws.amazon.com/sagemaker/latest/dg/k-means.html
