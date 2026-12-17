# D1-L09 · Dataset Splitting, Data Leakage, and Class Imbalance

> **Domain 1 · Task 1.3** · ~60 minutes · Related labs: `D1-L06-LAB`, `D2-L07-LAB`
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

A model's reported accuracy is only as honest as its evaluation split. This
lesson covers how to split data into training, validation and test sets
(random, stratified, grouped, time-based), how **data leakage** silently
inflates metrics, and how to handle **class imbalance** and **data
augmentation**. These ideas appear in many exam scenarios phrased as "the
model performs well in testing but poorly in production".

## 2. Learning objectives

1. Explain the roles of training, validation and test sets and typical ratios.
2. Choose random, stratified, group-aware or time-based splits.
3. Identify target leakage, train-test contamination, temporal leakage and
   preprocessing leakage, and prevent each.
4. Handle class imbalance with resampling, class weights, threshold tuning
   and appropriate metrics.
5. Apply data augmentation and shuffling correctly.

## 3. Technical foundations

- **Training set:** fits model parameters.
- **Validation set:** tunes hyperparameters, selects models, early stopping.
- **Test set:** touched once, at the end, for an unbiased estimate.
  Re-using it for decisions turns it into a validation set.
- **Typical ratios:** 70/15/15 or 80/10/10; with millions of rows, 98/1/1 is
  enough; with small data, use **k-fold cross-validation** instead of a fixed
  validation set (D2-L07).

**Shuffling** removes ordering artefacts (files sorted by label or date)
before random splits and between epochs for SGD. Do **not** shuffle across
time for forecasting or time-dependent problems.

## 4. Detailed explanations

### Split strategies

| Strategy | How | Use when |
|---|---|---|
| Random | Shuffle, cut | i.i.d. rows, balanced classes |
| Stratified | Preserve label proportions in each split | Imbalanced classification |
| Group (GroupKFold / group split) | All rows of an entity (patient, customer, device) in one split | Multiple rows per entity |
| Time-based | Train on past, validate/test on later periods | Forecasting, drift-prone domains, any model used on future data |

### Types of leakage

1. **Target leakage:** a feature encodes the label or is produced after the
   outcome. Example: `refund_issued` when predicting `complaint_filed`;
   `account_closed_date` for churn.
2. **Train-test contamination:** duplicates or the same entity in both sets.
3. **Temporal leakage:** random split on time series; features aggregated
   using future data (see point-in-time joins, D1-L06).
4. **Preprocessing leakage:** fitting scalers, imputers, encoders, feature
   selection or SMOTE on the full dataset before splitting.

Symptoms: suspiciously high validation scores (AUC 0.99 on a hard problem), a
single feature dominating importance, and a large gap between offline and
production performance.

### Class imbalance

With 1% fraud, predicting "not fraud" always gives 99% accuracy. Remedies:

- **Metrics:** precision, recall, F1, PR-AUC, ROC-AUC; never accuracy alone.
- **Resampling (training data only):** random undersampling of the majority,
  random oversampling of the minority, **SMOTE** (synthetic minority
  interpolation).
- **Class/sample weights:** `class_weight="balanced"` (scikit-learn),
  `scale_pos_weight = negatives/positives` (XGBoost).
- **Threshold tuning:** choose the decision threshold on validation data to
  meet a business precision/recall target.
- **Anomaly detection framing** when positives are extremely rare.

### Data augmentation

Creates label-preserving variants to enlarge training data: image flips,
crops, colour jitter; audio time-shift/noise; text back-translation or
synonym replacement. Apply **only to the training set**, never to
validation/test, and make sure transformations preserve the label (a flipped
"6" may become a "9").

## 5. AWS service architecture

```
S3 curated ─► SageMaker Processing (split.py)
               - dedupe → group/time/stratified split → fit preprocessing on train only
               - write s3://…/features/v7/{train,validation,test}/ + split_manifest.json (row counts, date ranges, hash)
            ─► Training job channels: train, validation   (test held back for the evaluation step)
            ─► Evaluation ProcessingStep uses test only  ─► evaluation.json ─► Model Registry metrics
```

Data Wrangler also offers a *Split data* transform (randomized, ordered,
stratified, split by key).

## 6. Python implementation

```python
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit

df = df.drop_duplicates()

# 1) Time-based split for anything predicting the future
cut_val, cut_test = pd.Timestamp("2025-07-01"), pd.Timestamp("2025-10-01")
train = df[df.signup_date < cut_val]
val = df[(df.signup_date >= cut_val) & (df.signup_date < cut_test)]
test = df[df.signup_date >= cut_test]

# 2) Stratified split when rows are i.i.d.
train, temp = train_test_split(df, test_size=0.3, stratify=df["churned"], random_state=42)
val, test = train_test_split(temp, test_size=0.5, stratify=temp["churned"], random_state=42)

# 3) Group split so one customer never appears in two sets
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df, groups=df["customer_id"]))
```

Imbalance handled inside cross-validation without leakage:

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

pipe = Pipeline([("scale", StandardScaler()),
                 ("clf", LogisticRegression(class_weight="balanced", max_iter=1000))])
scores = cross_val_score(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                         scoring="average_precision")   # PR-AUC, robust to imbalance
```

Because the scaler is *inside* the pipeline, each fold fits it on that fold's
training part only.

## 7. AWS CLI implementation

Splits are produced by jobs, so the CLI's role is to verify them:

```bash
# Confirm each split exists and inspect sizes
for s in train validation test; do
  aws s3 ls "s3://<bucket>/features/churn/v7/$s/" --recursive --summarize | tail -2
done
# Read the split manifest produced by the processing job
aws s3 cp s3://<bucket>/features/churn/v7/split_manifest.json - | python -m json.tool
# Training channels reference only train/validation
aws sagemaker describe-training-job --training-job-name <job> \
  --query 'InputDataConfig[].{Channel:ChannelName,S3:DataSource.S3DataSource.S3Uri}'
```

## 8. Architecture diagram

```mermaid
flowchart LR
  D[(Curated data)] --> DD[Deduplicate]
  DD --> S{Split strategy}
  S -->|time| T1[Past → train]
  S -->|time| T2[Next period → validation]
  S -->|time| T3[Latest → test]
  T1 --> FIT[Fit imputer/scaler/encoder<br/>+ resample/augment]
  FIT --> TRN[Train model]
  T2 -->|transform only| TUNE[Tune / early stop]
  T3 -->|transform only, once| EVAL[Final evaluation]
```

## 9. Practical engineering scenario

A predictive-maintenance model shows 0.97 AUC offline but misses most
failures in production. Investigation finds: rows are hourly readings from
2,000 machines randomly split (the same machine in train and test), a feature
`maintenance_ticket_open` is created *after* failures, and the scaler was
fitted on all data.

**Fixes.** Split by machine **and** time (train on earlier months, test on
later months for unseen machines); drop the post-outcome feature; fit
preprocessing in a pipeline on training data. Re-measured AUC drops to 0.81 —
lower but honest, and production performance now matches.

## 10. Hands-on lab

`D1-L06-LAB` step 3 demonstrates leakage numerically (a future-derived
feature inflates AUC). `D2-L07-LAB` compares accuracy vs PR-AUC on the
imbalanced transactions data and tunes thresholds. Quick exercise: in the
D1-L06 lab, change the split from time-based to random and compare AUC.

## 11. Common mistakes

- Random splits on time-series or multi-row-per-entity data.
- Oversampling (or SMOTE) before splitting — synthetic copies leak into test.
- Augmenting validation/test data.
- Tuning hyperparameters against the test set.
- Reporting accuracy on imbalanced data.
- Not fixing `random_state`, making splits irreproducible.

## 12. Troubleshooting

| Symptom | Likely leakage/imbalance cause | Check |
|---|---|---|
| Validation ≫ production performance | Temporal or entity leakage | Overlap of IDs/dates across splits |
| One feature has huge importance | Target leakage | Was the feature known at prediction time? |
| 99% accuracy, zero recall | Imbalance + wrong metric | Confusion matrix, PR-AUC |
| Metrics vary wildly between runs | Small validation set, no stratification | Stratified k-fold CV, fixed seeds |

## 13. Certification examination questions

**Q1.** A model forecasts next-month demand. The engineer randomly splits
three years of daily data into train and test and gets very low error, but
production error is high. What should the engineer do?

A. Increase the test set size.
B. Use a time-based split, training on earlier periods and testing on later periods.
C. Apply SMOTE.
D. Use stratified sampling.

<details><summary>Answer</summary>

**B.** Random splits let the model learn from the future; time-based splits
mirror production. A, C and D don't fix temporal leakage.
</details>

**Q2.** A fraud dataset has 0.5% positive cases. Which TWO actions are
appropriate? (Choose 2.)

A. Evaluate with accuracy.
B. Set `scale_pos_weight` in XGBoost to the negative/positive ratio.
C. Apply SMOTE to the training split only.
D. Apply SMOTE before splitting the dataset.
E. Remove all positive cases from the validation set.

<details><summary>Answer</summary>

**B and C.** Class weighting and training-only oversampling address imbalance.
Accuracy (A) is misleading; SMOTE before splitting (D) leaks synthetic copies
into evaluation; E makes validation meaningless.
</details>

**Q3.** A hospital dataset has multiple visits per patient. Which split
prevents the model from memorising patient-specific patterns that inflate
test scores?

A. Random split by visit
B. Stratified split by diagnosis
C. Group split by patient ID
D. Split by visit date only

<details><summary>Answer</summary>

**C.** Grouping keeps all visits of a patient in one split. Random (A) and
stratified (B) splits put the same patient in train and test; date-only (D)
may still mix patients.
</details>

## 14. Knowledge assessment

1. Why must the test set be used only once?
2. Give one example each of target leakage and preprocessing leakage.
3. Which metrics would you report for a 1%-positive problem?

<details><summary>Model answers</summary>

1. Every decision made using it (model choice, thresholds) fits to it, so its
   estimate becomes optimistically biased.
2. Target: using `cancellation_reason` to predict churn. Preprocessing:
   fitting StandardScaler on the whole dataset before splitting.
3. Precision, recall, F1 at the chosen threshold, PR-AUC (and ROC-AUC), plus
   the confusion matrix.
</details>

Interactive: `aws-ml-course quiz D1-L09`.

## 15. Key takeaways

- Train / validation / test have distinct jobs; protect the test set.
- Split by time for future predictions, by group for multi-row entities,
  stratify for imbalance.
- Fit every data-dependent step (imputation, scaling, encoding, selection,
  resampling) on training data only — use pipelines.
- Imbalance: right metrics, weights or resampling, threshold tuning.
- Augment training data only, with label-preserving transforms.

## 16. Official documentation and references

- Data Wrangler split data transform: https://docs.aws.amazon.com/sagemaker/latest/dg/data-wrangler-transform.html
- XGBoost hyperparameters (`scale_pos_weight`): https://docs.aws.amazon.com/sagemaker/latest/dg/xgboost_hyperparameters.html
- ML Lens - data processing best practices: https://docs.aws.amazon.com/wellarchitected/latest/machine-learning-lens/data-processing.html
- scikit-learn cross-validation and splitters: https://scikit-learn.org/stable/modules/cross_validation.html
- imbalanced-learn (SMOTE): https://imbalanced-learn.org/stable/
