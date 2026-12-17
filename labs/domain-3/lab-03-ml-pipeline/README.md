# D3-L06-LAB · Build an ML pipeline with a quality gate, step caching, a model registry and an experiment log

SageMaker Pipelines turns process, train, evaluate and register into a DAG with parameters, step caching, a condition step and a model registry. This lab runs the same DAG locally with a small engine that mirrors the SageMaker semantics, so you can see caching, the quality gate and approval workflow without paying for jobs. Everything runs locally; the only AWS step uploads a pipeline *definition* (definitions are free; executions would run billable jobs and are never started).

## Objectives

- Run a process -> train -> evaluate -> condition -> register pipeline with parameters, like SageMaker Pipelines
- See step caching skip unchanged steps when only a downstream parameter changes
- Register model versions with metrics and approval status in a local model registry
- Approve a version and resolve "latest approved" the way a deployment pipeline would
- Watch the quality gate route a weak model to a FailStep
- Optionally render the equivalent SageMaker pipeline definition and create (upsert) it without executing it

## Prerequisites

- Lessons D3-L06 (and D2-L06, D3-L08)

## Packages

`scikit-learn`, `pandas`, `numpy`, `boto3 (optional AWS step)`

## AWS permissions (optional AWS steps only)

- sagemaker:CreatePipeline, sagemaker:UpdatePipeline, sagemaker:DescribePipeline, sagemaker:DeletePipeline, sagemaker:AddTags
- iam:PassRole on the pipeline execution role

## Files

| File | Purpose |
|---|---|
| `src/preprocess.py` | Process step: synthetic churn data, train/validation/test split |
| `src/pipeline.py` | Local pipeline engine: parameters, cached steps, CheckAUC condition, FailStep, RegisterModel, experiment log |
| `src/evaluate.py` | Evaluate step: writes evaluation.json (the PropertyFile the condition reads) |
| `src/registry.py` | Local model registry: list, approve, reject, latest-approved |
| `src/sagemaker_pipeline.py` | [AWS] Render the equivalent pipeline definition JSON and create/update it; `--delete` removes it |
| `validate.py` | Checks the execution log, cache hits, FailStep routing and registry state |

## Configuration

Pipeline parameters are command-line flags: `--auc-threshold` (ParameterFloat AucThreshold), `--max-iter` (ParameterInteger MaxIter), `--learning-rate`. The optional AWS step needs `MLA_SAGEMAKER_ROLE_ARN` (a role SageMaker can assume) and uses `MLA_RESOURCE_PREFIX` for the pipeline name.

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Run the pipeline (AucThreshold=0.60, MaxIter=300, an over-trained model) | `python src/pipeline.py --auc-threshold 0.60 --max-iter 300` | local |
| 2 | Rerun with MaxIter=50 (process step is a cache hit; the smaller model generalizes better) | `python src/pipeline.py --auc-threshold 0.60 --max-iter 50` | local |
| 3 | Approve the best version and resolve the latest approved model | `python src/registry.py approve --best && python src/registry.py list && python src/registry.py latest-approved` | local |
| 4 | Raise the threshold to 0.95 (condition fails, FailStep) | `python src/pipeline.py --auc-threshold 0.95 --max-iter 300 --expect-fail` | local |
| 5 | Render the SageMaker pipeline definition and upsert it (no execution) | `python src/sagemaker_pipeline.py` | AWS |

## Run it

```bash
aws-ml-course lab D3-L06-LAB                 # overview
aws-ml-course lab run D3-L06-LAB             # local steps
aws-ml-course lab run D3-L06-LAB --step 2    # one step
aws-ml-course lab validate D3-L06-LAB
aws-ml-course lab run D3-L06-LAB --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

1. **Run 1** executes every step. MaxIter=300 over-trains the gradient-boosted model (AUC about 0.65) but it still clears the 0.60 gate and is registered as version 1 with status `PendingManualApproval`.
2. **Run 2** changes only MaxIter. The Process step's cache key (step name + inputs + arguments) is unchanged, so it is a cache hit, exactly like `CacheConfig(enable_caching=True)`. The smaller model generalizes better (AUC about 0.68) and becomes version 2.
3. **Approval** is a separate, human (or automated) action. `latest-approved` is what a deployment pipeline resolves; in AWS the status change emits an EventBridge event that can trigger deployment (D3-L07).
4. **Run 4** raises AucThreshold to 0.95. Process and Train are both cache hits, Evaluate runs, the condition is false, and the run ends in the `BelowThreshold` FailStep with nothing registered.

Exam angles: caching skips steps whose inputs did not change; ConditionStep + FailStep is the quality gate; Model Registry approval status drives CI/CD; lineage (data hash, parameters) is recorded per version.

## Expected output

Run 1 executes all steps and registers version 1 (PendingManualApproval).
Run 2 reports "Process: cache hit" and registers version 2 with a higher AUC (about 0.68 vs 0.65).
The best version becomes Approved; latest-approved returns it.
Run 4 stops at the FailStep "BelowThreshold" and registers nothing.

## Validation

`aws-ml-course lab validate D3-L06-LAB` runs `python validate.py`, which checks:

- The experiment log exists and has at least 3 executions
- A rerun reused the cached Process step
- A run ended in the FailStep
- The registry has at least 2 versions and at least one is Approved
- The approved version is the one with the best AUC
- Every version records its data lineage

## Exercises

1. Rerun step 2 with `--learning-rate 0.02 --max-iter 200`. Which steps are cache hits? Register and approve the new version if it is better.
2. Reject version 1 with `python src/registry.py reject --version 1`. What does `latest-approved` return now?
3. Edit `src/preprocess.py` (for example change the split seed) and rerun. Why does every step execute again?
4. Open `output/sagemaker_pipeline_definition.json` (after the AWS step) and find the JsonGet that reads the PropertyFile.

## Troubleshooting

| Problem | Fix |
|---|---|
| Run 2 shows `Process: executed` instead of a cache hit | Something changed the Process inputs (data, code or arguments). Run `aws-ml-course lab cleanup D3-L06-LAB` and run all steps again |
| Step 1 or 2 ends in the FailStep | Your scikit-learn version produced a lower AUC. Lower `--auc-threshold` in lab.yaml or run the script directly with a lower threshold |
| `Set MLA_SAGEMAKER_ROLE_ARN first.` | Export the ARN of a SageMaker execution role before the AWS step |
| `ValidationException` on create_pipeline | Check the role ARN and that IMAGE/code paths are set if you edited the definition |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D3-L06-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D3-L06-LAB         # local: python -m aws_ml_course.labkit clean
aws-ml-course lab cleanup D3-L06-LAB --aws   # AWS: deletes what the AWS steps created (type 'delete')
```

**Cost:** Local steps are free. Creating a pipeline definition is free; this lab never starts an execution (which would bill ml.m5.large processing and training time). Delete the definition with the cleanup command.
