# D1-L06-LAB · Feature engineering, selection, leakage, pre-training bias and Feature Store definitions

Accompanies lessons **D1-L05** (transformation), **D1-L06** (feature engineering and SageMaker Feature Store), **D1-L08** (pre-training bias) and **D1-L09** (leakage). Steps 1-4 are local. Step 5 optionally creates a tiny online feature group and deletes it in the same step.

## Objectives

- Engineer ratio and cyclical features in a reusable scikit-learn preprocessing pipeline
- Rank and select features with mutual information, L1 regularization and permutation importance
- Demonstrate target leakage from a future-derived aggregate and fix it with a point-in-time join
- Compute pre-training bias metrics (CI, DPL) for age_group before and after oversampling
- Generate SageMaker Feature Store feature definitions and optionally create, ingest, read and delete a feature group

## Prerequisites

- Lessons D1-L05, D1-L06 (and D1-L08, D1-L09 for steps 3)

## Packages

`pandas`, `numpy`, `scikit-learn`, `boto3 (optional AWS step)`

## AWS permissions (optional AWS steps only)

- sagemaker:CreateFeatureGroup, sagemaker:DescribeFeatureGroup, sagemaker:DeleteFeatureGroup, sagemaker:AddTags
- sagemaker:PutRecord, sagemaker:GetRecord (sagemaker-featurestore-runtime)

## Files

| File | Purpose |
|---|---|
| `src/features.py` | Shared feature code: `add_features`, `build_preprocessor` (ColumnTransformer), `time_split`. Contains the D1-L05 exercises |
| `src/run_features.py` | Step 1: baseline vs engineered features -> `output/features_report.json` |
| `src/selection.py` | Step 2: mutual information, L1 logistic regression, permutation importance; two noise columns act as a control -> `output/selection.json` |
| `src/leakage.py` | Step 3a: future-derived ticket count vs `merge_asof` point-in-time feature -> `output/leakage.json` |
| `src/bias_pretraining.py` | Step 3b: Class Imbalance (CI) and Difference in Proportions of Labels (DPL) for `age_group = under_30` -> `output/bias_pretraining.json` |
| `src/feature_definitions.py` | Step 4: CreateFeatureGroup request body -> `output/feature_definitions.json`, `output/feature_sample.csv` |
| `src/feature_store_aws.py` | Step 5 (AWS): create online feature group, PutRecord x50, GetRecord, delete; `--delete-only` for cleanup |
| `validate.py` | Checks outputs |

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Engineer features and compare baseline vs engineered AUC | `python src/run_features.py` | local |
| 2 | Rank and select features (MI, L1, permutation) | `python src/selection.py` | local |
| 3 | Leakage demo (future aggregate vs point-in-time join) and pre-training bias (CI, DPL) | `python src/leakage.py && python src/bias_pretraining.py` | local |
| 4 | Generate Feature Store feature definitions | `python src/feature_definitions.py` | local |
| 5 | Create an online feature group, ingest 50 records, read one back, delete it | `python src/feature_store_aws.py` | AWS, billable |

## Run it

```bash
aws-ml-course lab D1-L06-LAB                 # overview
aws-ml-course lab run D1-L06-LAB             # local steps
aws-ml-course lab run D1-L06-LAB --step 2    # one step
aws-ml-course lab validate D1-L06-LAB
aws-ml-course lab run D1-L06-LAB --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

`age_group` is derived from `age` in `add_features` (under_30, 30_49, 50_plus) because the raw data stores age only. CI and DPL follow the SageMaker Clarify definitions: CI = (n_a - n_d) / (n_a + n_d) for the facet d; DPL = q_a - q_d where q is the proportion of the favourable label (retained, `churned = 0`). The leakage demo builds a support-ticket event table: churners open cancellation tickets *after* the snapshot date, so an all-time count leaks the label. `pd.merge_asof(direction='backward')` is the pandas equivalent of a Feature Store point-in-time query.

## Expected output

Engineered features raise logistic-regression ROC AUC over the raw numeric baseline.
The leaky "all-time ticket count" feature gives an implausibly high AUC; the point-in-time feature does not.
Oversampling under_30 customers drives CI toward 0 but leaves DPL unchanged.

## Validation

`aws-ml-course lab validate D1-L06-LAB` runs `python validate.py`, which checks:

- engineered features do not reduce AUC
- noise features are not selected and the selected subset keeps AUC
- the leaky feature inflates AUC by more than 0.05
- oversampling drives CI to about 0 while DPL stays about the same
- Feature Store types are String / Fractional / Integral as expected

## Exercises

1. D1-L05: swap `StandardScaler` for `RobustScaler` in `features.py` and compare step 1 AUC.
2. D1-L05: target-encode `region` with `sklearn.preprocessing.TargetEncoder` (it cross-fits internally).
3. D1-L09: change `time_split` to a random split and compare AUC. Why is the time split the honest one?
4. D1-L08: compute CI and DPL for `channel = partner` instead of age_group.

## Troubleshooting

| Problem | Fix |
|---|---|
| `FutureWarning` from scikit-learn about `C`/`penalty` | Newer scikit-learn renamed the parameters; `labkit.logistic_regression` translates C to alpha = 1/C |
| Step 5 `ResourceInUse` | A feature group with the same name exists; run `aws-ml-course lab cleanup D1-L06-LAB --aws` |
| Step 5 `ValidationException` on event_time | Event time must be Fractional (Unix seconds) or ISO-8601 String |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D1-L06-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D1-L06-LAB         # local: python -m aws_ml_course.labkit clean
aws-ml-course lab cleanup D1-L06-LAB --aws   # AWS: deletes what the AWS steps created (type 'delete')
```

**Cost:** local steps are free. Step 5 creates an online feature group for a few minutes and writes 50 records (cents); the step deletes it before finishing.
