# D1-L04-LAB · Clean and validate data - profiling, validation rules, fit/apply cleaning, outlier detection

Accompanies lesson **D1-L04** (data cleaning) and supports D1-L08 (data quality). Runs locally on synthetic data with known, injected problems so you can measure how well each technique works.

## Objectives

- Profile a dirty dataset (missing values, duplicates, inconsistent categories, impossible values, outliers)
- Express data-quality expectations as executable validation rules (like Glue Data Quality / Deequ)
- Clean with fit/apply separation so training statistics are reused at inference time
- Compare z-score, IQR and Isolation Forest outlier detection against known injected outliers
- Produce a machine-readable quality report

## Prerequisites

- Lesson D1-L04

## Packages

`pandas`, `numpy`, `scikit-learn`

## Files

| File | Purpose |
|---|---|
| `src/make_raw.py` | Creates `output/raw.csv` (missing values, messy region strings, negative fees, impossible ages, 60 duplicates, 30 usage outliers) and `output/truth_outliers.json` |
| `src/profile_data.py` | Column profile -> `output/profile.json` |
| `src/rules.py` | Declarative validation rules with their AWS Glue Data Quality (DQDL) equivalents |
| `src/check_rules.py` | Runs the rules on a CSV and writes a JSON report (`--strict` exits 1 on failure, like a pipeline gate) |
| `src/cleaning.py` | `standardize` (stateless), `fit` (statistics from training data only) and `apply` |
| `src/run_cleaning.py` | Time-based split, fit on train, apply to train and test |
| `src/outliers.py` | z-score vs IQR vs log-space IQR vs Isolation Forest, scored against ground truth |
| `src/report.py` | Writes `output/quality_report.json` |
| `validate.py` | Checks the report |

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Create the raw dataset and profile it | `python src/make_raw.py && python src/profile_data.py` | local |
| 2 | Run validation rules on raw data (failures expected) | `python src/check_rules.py output/raw.csv --report output/validation_raw.json` | local |
| 3 | Fit cleaning on the training period, apply to train and test, re-validate | `python src/run_cleaning.py && python src/check_rules.py output/clean_test.csv --report output/validation_clean.json --strict` | local |
| 4 | Compare outlier detectors | `python src/outliers.py` | local |
| 5 | Write the quality report | `python src/report.py` | local |

## Run it

```bash
aws-ml-course lab D1-L04-LAB                 # overview
aws-ml-course lab run D1-L04-LAB             # local steps
aws-ml-course lab run D1-L04-LAB --step 2    # one step
aws-ml-course lab validate D1-L04-LAB
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

The key design is **fit/apply separation**: `fit()` computes medians and outlier bounds from the training period only and returns a plain dictionary; `apply()` uses that dictionary for training, test and (in production) inference data. Store the dictionary with the model artifact, or implement the same logic in a SageMaker Processing job or Data Wrangler flow, so training and serving see identical transformations (no training-serving skew). The rule file shows how each check maps to DQDL in AWS Glue Data Quality.

## Expected output

Raw data fails several rules (completeness, uniqueness, allowed values, ranges).
Cleaned test data passes every rule using statistics fitted on the training period only.
Log-space IQR recovers all injected usage outliers with far fewer false alarms than raw IQR;
compare precision/recall of z-score and Isolation Forest and explain the differences.

## Validation

`aws-ml-course lab validate D1-L04-LAB` runs `python validate.py`, which checks:

- raw data fails at least four rules
- cleaned test data passes every rule
- cleaning statistics were fitted on the training period only
- log-space IQR recovers >= 90% of injected outliers and is more precise than raw IQR
- missing-value indicator columns were added

## Exercises

1. Replace median imputation for `age` with a KNN imputer fitted on training data. Does validation still pass?
2. Add a rule that `tenure_months` is between 0 and 120 and make it fail on purpose.
3. Lower Isolation Forest `contamination` to 0.005 and explain the precision/recall change.

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: output/raw.csv` | Run step 1 |
| `ModuleNotFoundError: rules` | Run scripts from the lab directory (the CLI does this for you) |
| Step 3 exits with code 1 | A rule still fails on cleaned data: read the table, fix `cleaning.py`, rerun step 3 |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D1-L04-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D1-L04-LAB         # local: python -m aws_ml_course.labkit clean
```

**Cost:** free (local only).
