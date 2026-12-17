# D2-L04 · SageMaker Training Jobs, Script Mode, and Distributed Training

> **Domain 2 · Task 2.2 Train, fine-tune, and customize models** · ~75 minutes · Lab: `D2-L04-LAB`
> Exam scope: MLA-C02 and MLA-C01. BYOC details are C01-only (removed from C02 skill 3.2) but kept for practice.

## 1. Lesson overview

A SageMaker training job is an ephemeral, managed cluster that pulls a
container image, mounts or downloads your data, runs your training code,
uploads `model.tar.gz` to S3, and shuts down — billing per second. This
lesson explains the job lifecycle, **script mode** with framework containers
(scikit-learn, XGBoost, PyTorch, TensorFlow, Hugging Face), the container
contract (`/opt/ml/...` paths and `SM_*` environment variables), **managed
Spot training** with checkpoints, **distributed training** (data and model
parallelism), and the training-time knobs the exam tests: epochs, batch size,
early stopping, instance choice.

## 2. Learning objectives

1. Describe the training job lifecycle and the `/opt/ml` directory contract.
2. Write a script-mode training script that reads hyperparameters, channels
   and writes the model to `SM_MODEL_DIR`.
3. Configure managed Spot training with checkpointing and `max_wait`.
4. Choose distributed strategies (data parallel, model parallel, parameter
   server vs all-reduce) and instance types (CPU vs GPU vs Trainium).
5. Reduce training time and cost: early stopping, input modes, warm pools,
   right-sized instances.

## 3. Technical foundations

**Epoch:** one pass over the training data. **Batch size:** examples per
gradient update. **Step/iteration:** one update; steps per epoch = N /
batch size. Larger batches use hardware more efficiently but may generalise
worse and need learning-rate adjustment; smaller batches give noisier
gradients (a mild regulariser) and slower epochs.

**Convergence:** training loss decreasing and validation loss flattening.
**Early stopping** halts when the validation metric stops improving for
*patience* rounds/epochs — saves money and prevents overfitting.

**Data parallelism:** each worker holds a full model copy, processes a
different data shard, and gradients are averaged (all-reduce, e.g. the
SageMaker distributed data parallel library or PyTorch DDP). **Model
parallelism:** the model is split across devices (pipeline or tensor
parallelism) because it does not fit in one GPU's memory (large models,
FMs). **Parameter servers** (older TensorFlow pattern) centralise weights;
all-reduce is now more common on GPUs.

## 4. Detailed explanations

### Training job lifecycle

1. `CreateTrainingJob` with: algorithm image (built-in or framework), role,
   input channels (S3/EFS/FSx), output S3 path, resource config (instance
   type/count/volume), stopping condition (`MaxRuntimeInSeconds`,
   `MaxWaitTimeInSeconds` for Spot), hyperparameters, optional VPC config,
   KMS keys, network isolation, checkpoint config, metric definitions.
2. **Starting → Downloading → Training → Uploading → Completed** (secondary
   statuses visible via `DescribeTrainingJob`).
3. Logs stream to CloudWatch Logs `/aws/sagemaker/TrainingJobs`; metrics
   matched by regex `MetricDefinitions` appear in CloudWatch and the console.

### The container contract

| Path / variable | Meaning |
|---|---|
| `/opt/ml/input/data/<channel>/` · `SM_CHANNEL_<CHANNEL>` | Channel data (File/Fast File mode) |
| `/opt/ml/input/config/hyperparameters.json` | Hyperparameters (script mode also passes them as CLI args) |
| `/opt/ml/model/` · `SM_MODEL_DIR` | Save the model here → uploaded as `model.tar.gz` |
| `/opt/ml/output/data/` · `SM_OUTPUT_DATA_DIR` | Extra artifacts (plots, metrics) → `output.tar.gz` |
| `/opt/ml/checkpoints/` | Synced to `CheckpointS3Uri` (Spot resilience) |
| `SM_NUM_GPUS`, `SM_HOSTS`, `SM_CURRENT_HOST` | Cluster information |
| `/opt/ml/output/failure` | Write a failure reason here |

### Script mode

You keep training code in a normal Python script; the framework estimator
(`SKLearn`, `XGBoost`, `PyTorch`, `TensorFlow`, `HuggingFace`) runs it inside
an AWS-maintained container, installing `requirements.txt` from `source_dir`.
No Docker work required. **Bring your own container (BYOC)** is for
unsupported frameworks or strict dependency control: build an image that
follows the contract (an executable named `train`), push to Amazon ECR, and
pass `image_uri`. **[C01 only]** BYOC was removed from the C02 skill list but
remains a common production pattern.

### Managed Spot training

`use_spot_instances=True` can save up to ~90% versus On-Demand. Spot capacity
can be interrupted: set `max_wait >= max_run`, and **write checkpoints** to
`/opt/ml/checkpoints` so a resumed job continues instead of restarting.
Billable time is only the time actually used; the job reports the savings.

### Other speed/cost levers

- **Input mode:** Fast File/Pipe avoid long downloads (D1-L01).
- **Warm pools** (`keep_alive_period_in_seconds`) reuse provisioned
  infrastructure across consecutive jobs (fast iteration, HPO).
- **Instance choice:** CPU (ml.m5/ml.c5) for tree models and small data; GPU
  (ml.g5, ml.p4d/p5) for deep learning; AWS Trainium (ml.trn1) for
  cost-efficient deep learning training; profile with SageMaker Profiler /
  Debugger to find bottlenecks.
- **Heterogeneous clusters** **[Advanced]**: CPU instances for data loading
  with GPU instances for training.
- **SageMaker HyperPod** **[Advanced]**: resilient persistent clusters for
  very large FM training.

## 5. AWS service architecture

```
SageMaker Python SDK / boto3 ─CreateTrainingJob─► SageMaker control plane
     ├─ pulls image from ECR (framework, built-in, or your BYOC image)
     ├─ provisions ml.* instances (optionally in your VPC subnets, network isolation)
     ├─ channels: S3 (File/FastFile/Pipe), EFS, FSx for Lustre → /opt/ml/input/data/
     ├─ runs train script; logs → CloudWatch Logs; metrics → CloudWatch
     ├─ checkpoints /opt/ml/checkpoints ↔ S3 (Spot)
     └─ uploads /opt/ml/model → s3://…/output/model.tar.gz (KMS-encrypted)
```

IAM: the execution role needs S3 read on inputs and write on output,
`ecr:GetAuthorizationToken`/`BatchGetImage` for custom images, CloudWatch
Logs write, and KMS permissions. The caller needs `iam:PassRole` on the
execution role.

## 6. Python implementation

A script-mode training script (lab `src/train.py`, simplified):

```python
import argparse, json, os
import joblib, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--learning-rate", type=float, default=0.1)   # hyperparameters arrive as CLI args
    p.add_argument("--max-iter", type=int, default=200)
    p.add_argument("--max-depth", type=int, default=None)
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "output/model"))
    p.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "output/data/train"))
    p.add_argument("--validation", default=os.environ.get("SM_CHANNEL_VALIDATION", "output/data/validation"))
    return p.parse_args()

def load(channel_dir):
    df = pd.concat(pd.read_csv(os.path.join(channel_dir, f)) for f in os.listdir(channel_dir) if f.endswith(".csv"))
    return df.drop(columns=["churned"]), df["churned"]

if __name__ == "__main__":
    args = parse_args()
    X_tr, y_tr = load(args.train)
    X_va, y_va = load(args.validation)
    model = HistGradientBoostingClassifier(learning_rate=args.learning_rate, max_iter=args.max_iter,
                                           max_depth=args.max_depth, early_stopping=True, random_state=0)
    model.fit(X_tr, y_tr)
    auc = roc_auc_score(y_va, model.predict_proba(X_va)[:, 1])
    print(f"validation:auc={auc:.4f}")        # parsed by MetricDefinitions regex
    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(args.model_dir, "model.joblib"))
    with open(os.path.join(args.model_dir, "metrics.json"), "w") as f:
        json.dump({"validation_auc": auc}, f)
```

Because defaults fall back to local paths, the same script runs on your
laptop and in SageMaker — the lab exercises both.

Launching it (lab `src/launch_sagemaker.py`):

```python
from sagemaker.sklearn.estimator import SKLearn

est = SKLearn(entry_point="train.py", source_dir="src", framework_version="1.2-1",
              role=role, instance_type="ml.m5.large", instance_count=1,
              hyperparameters={"learning-rate": 0.05, "max-iter": 300},
              metric_definitions=[{"Name": "validation:auc", "Regex": "validation:auc=([0-9.]+)"}],
              use_spot_instances=True, max_run=900, max_wait=1800,
              checkpoint_s3_uri=f"s3://{bucket}/checkpoints/churn/",
              tags=[{"Key": "Project", "Value": "mla-academy"}])
est.fit({"train": f"s3://{bucket}/features/churn/train/", "validation": f"s3://{bucket}/features/churn/validation/"})
print(est.model_data)   # s3://.../output/model.tar.gz
```

Distributed PyTorch data parallel (configuration only):

```python
from sagemaker.pytorch import PyTorch
est = PyTorch(entry_point="train_ddp.py", framework_version="2.2", py_version="py310",
              instance_type="ml.g5.12xlarge", instance_count=2, role=role,
              distribution={"torch_distributed": {"enabled": True}})  # torchrun across nodes
```

## 7. AWS CLI implementation

```bash
aws sagemaker list-training-jobs --sort-by CreationTime --sort-order Descending --max-results 5
aws sagemaker describe-training-job --training-job-name <job> --query \
  '{Status:TrainingJobStatus,Secondary:SecondaryStatus,Billable:BillableTimeInSeconds,Training:TrainingTimeInSeconds,Spot:EnableManagedSpotTraining,Model:ModelArtifacts.S3ModelArtifacts,Failure:FailureReason}'
aws logs tail /aws/sagemaker/TrainingJobs --log-stream-name-prefix <job> --since 1h
aws sagemaker stop-training-job --training-job-name <job>
```

`BillableTimeInSeconds` vs `TrainingTimeInSeconds` shows Spot savings.

## 8. Architecture diagram

```mermaid
sequenceDiagram
  participant Dev as Engineer (SDK)
  participant SM as SageMaker
  participant ECR
  participant S3
  participant CW as CloudWatch
  Dev->>SM: CreateTrainingJob (image, role, channels, HPs, Spot)
  SM->>ECR: Pull framework image
  SM->>S3: Download / stream channels
  SM->>SM: Run train.py (SM_* env vars)
  SM-->>CW: Logs + metrics (regex)
  SM->>S3: Sync /opt/ml/checkpoints (if interrupted, resume)
  SM->>S3: Upload model.tar.gz
  SM-->>Dev: Completed (billable seconds)
```

## 9. Practical engineering scenario

A computer-vision team trains a ResNet on 1.2 M images on one ml.p3.2xlarge
for 30 hours. Training is expensive and too slow for weekly retraining.

**Changes.** (1) Profile: GPU utilisation is 40% — data loading bound. Switch
to sharded data in Fast File mode or FSx for Lustre, increase data loader
workers. (2) Data-parallel training on 4 GPUs (`ml.g5.12xlarge`, PyTorch DDP)
with learning-rate scaling. (3) Managed Spot with checkpoints every epoch.
(4) Early stopping on validation loss. Result: ~6 hours wall clock and ~70%
lower cost; interrupted Spot jobs resume from the last epoch.

## 10. Hands-on lab

`aws-ml-course lab D2-L04-LAB`:

1. Prepare train/validation channels under `output/data/`.
2. Run `src/train.py` locally with SageMaker-style environment variables —
   exactly the contract a training container sees.
3. Package the model directory as `model.tar.gz` and inspect it.
4. Inspect the generated `CreateTrainingJob` request JSON
   (`src/render_request.py`) to learn every field.
5. *(Optional `--aws`, billable < $0.05)* run the same script as a real
   SageMaker training job with Spot.

## 11. Common mistakes

- Saving the model somewhere other than `/opt/ml/model` (nothing uploaded).
- Spot training without checkpoints, or `max_wait < max_run` (validation error).
- Choosing GPU instances for XGBoost on small tabular data (wasted money).
- Forgetting `iam:PassRole` for the caller.
- Hardcoding S3 paths inside the script instead of using channels.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ResourceLimitExceeded` | Instance quota | Service Quotas increase or different instance type |
| Job fails `ClientError: Data download failed` | Wrong S3 URI/permissions/KMS | Check URI, role S3 + KMS permissions, VPC endpoint |
| `AlgorithmError` with Python traceback | Bug in script/dependency | CloudWatch Logs; test locally first (lab step 2) |
| Long "Downloading" status | File mode, large data | Fast File/Pipe/FSx |
| Spot job restarts from epoch 0 | No checkpoint loading logic | Save and *load* from `/opt/ml/checkpoints` |
| Job in VPC can't reach S3 | No S3 gateway endpoint/NAT | Add S3 VPC endpoint |

## 13. Certification examination questions

**Q1.** A training job uses managed Spot Instances and is frequently
interrupted; each restart begins from scratch. What should the engineer do?

A. Switch to On-Demand instances.
B. Save checkpoints to /opt/ml/checkpoints with a checkpoint S3 URI and resume from them.
C. Increase `MaxRuntimeInSeconds`.
D. Use Pipe mode.

<details><summary>Answer</summary>

**B.** Checkpointing lets resumed Spot jobs continue. A removes savings; C and D
don't address restarts.
</details>

**Q2.** An engineer has existing PyTorch training code and wants to run it on
SageMaker with minimal changes and no Docker work. What should they use?

A. Build a custom container and push to ECR.
B. Script mode with the SageMaker PyTorch estimator.
C. SageMaker built-in Image Classification algorithm.
D. AWS Batch.

<details><summary>Answer</summary>

**B.** Script mode runs your script in an AWS-managed PyTorch container.
</details>

**Q3.** A model is too large to fit in a single GPU's memory. Which
distributed strategy is required?

A. Data parallelism
B. Model parallelism
C. Managed Spot training
D. Pipe mode

<details><summary>Answer</summary>

**B.** Model parallelism splits the model across devices. Data parallelism
replicates the full model on every device.
</details>

## 14. Knowledge assessment

1. Where must a training script save its model, and what happens next?
2. How do hyperparameters reach a script-mode script?
3. Name three ways to reduce training cost.

<details><summary>Model answers</summary>

1. `/opt/ml/model` (`SM_MODEL_DIR`); SageMaker tars it into `model.tar.gz` and
   uploads it to the output S3 path.
2. As command-line arguments (and in `/opt/ml/input/config/hyperparameters.json`).
3. Managed Spot with checkpoints, early stopping, right-sized/CPU instances,
   Fast File/Pipe input, warm pools for iterative runs, Trainium for DL.
</details>

Interactive: `aws-ml-course quiz D2-L04`.

## 15. Key takeaways

- Training jobs are ephemeral, per-second billed clusters following the
  `/opt/ml` contract.
- Script mode = your code, AWS container; BYOC for full control.
- Spot + checkpoints + `max_wait` = big savings.
- Data parallel when data is large; model parallel when the model is large.
- Early stopping, input modes, instance choice drive time and cost.

## 16. Official documentation and references

- How training works: https://docs.aws.amazon.com/sagemaker/latest/dg/how-it-works-training.html
- Script mode / frameworks: https://docs.aws.amazon.com/sagemaker/latest/dg/frameworks.html
- Managed Spot training: https://docs.aws.amazon.com/sagemaker/latest/dg/model-managed-spot-training.html
- Checkpoints: https://docs.aws.amazon.com/sagemaker/latest/dg/model-checkpoints.html
- Distributed training: https://docs.aws.amazon.com/sagemaker/latest/dg/distributed-training.html
- Warm pools: https://docs.aws.amazon.com/sagemaker/latest/dg/train-warm-pools.html
- Environment variables (sagemaker-training-toolkit): https://github.com/aws/sagemaker-training-toolkit/blob/master/ENVIRONMENT_VARIABLES.md
