# D3-L01 · Model Artifacts, Packaging, and Inference Containers

> **Domain 3 · Tasks 3.1, 3.2** · ~75 minutes · Lab: `D3-L01-LAB`
> Exam scope: MLA-C02 and MLA-C01. SageMaker Neo and BYOC are **C01-only** skills (removed from C02) but kept for practice.

## 1. Lesson overview

A trained model is just files until it is packaged with code that loads it,
parses requests, runs inference and formats responses — inside a container
that SageMaker AI (or ECS, EKS, Lambda) can run. This lesson explains
`model.tar.gz`, the SageMaker inference container contract (`/ping`,
`/invocations`, port 8080), framework containers with an `inference.py`
entry point, the SageMaker `Model` object, inference pipelines, bringing your
own container through Amazon ECR, and model compilation with SageMaker Neo.

## 2. Learning objectives

1. Describe the structure of `model.tar.gz` and where SageMaker extracts it.
2. Implement the inference handler functions `model_fn`, `input_fn`,
   `predict_fn`, `output_fn` for framework containers.
3. Explain the container HTTP contract for real-time and batch inference.
4. Choose between AWS-provided framework containers, pre-built built-in
   algorithm containers, extending a container, and BYOC.
5. Explain versioning and rollback of models and containers, and when to use
   SageMaker Neo / edge deployment.

## 3. Technical foundations

**Model artifact.** Training writes files to `/opt/ml/model`; SageMaker tars
them into `model.tar.gz` in S3. At deployment, SageMaker downloads and
extracts it to `/opt/ml/model` inside the inference container. For framework
containers, a `code/` directory inside the tarball (or `source_dir`) holds
`inference.py` and `requirements.txt`.

```
model.tar.gz
├── model.joblib            # or model.pth, saved_model/, xgboost-model ...
└── code/
    ├── inference.py        # handler functions
    └── requirements.txt
```

**Serialization formats.** joblib/pickle (scikit-learn — version-pinned,
never load untrusted pickles), XGBoost native JSON/UBJ, PyTorch state dict or
TorchScript, TensorFlow SavedModel, ONNX (framework-neutral).

**The inference container contract.** The container must start a web
server on port **8080** answering:

- `GET /ping` → HTTP 200 when healthy (SageMaker health checks).
- `POST /invocations` → body is the request payload with a `Content-Type`;
  response body with `Accept` type.

Batch Transform uses the same `/invocations` endpoint (plus optional
`/execution-parameters`). The container is started with the argument
`serve`.

## 4. Detailed explanations

### Framework inference handlers (SageMaker inference toolkit)

| Function | Input | Responsibility |
|---|---|---|
| `model_fn(model_dir)` | Path `/opt/ml/model` | Load and return the model (once per worker) |
| `input_fn(request_body, content_type)` | Raw bytes/string | Deserialize & validate (CSV, JSON, NPY) |
| `predict_fn(data, model)` | Output of input_fn | Run inference (apply preprocessing if packaged) |
| `output_fn(prediction, accept)` | Model output | Serialize response in requested format |

If you omit a function, the container's default is used (e.g. default
`predict_fn` calls `model.predict`).

### Container options

| Option | Effort | When |
|---|---|---|
| Built-in algorithm image | None | Model trained with a built-in algorithm |
| Framework container (SKLearn, XGBoost, PyTorch, TensorFlow, Hugging Face) + `inference.py` | Low | Most custom models |
| Large model inference (LMI / DJL Serving), Hugging Face TGI images | Low–medium | LLMs/FMs on SageMaker (D3-L09) |
| Extend an AWS container (`FROM` AWS DLC image) | Medium | Need extra system packages |
| Bring your own container (BYOC) | High | Unsupported framework, custom server, strict control |

All images are pulled from **Amazon ECR**; for BYOC you push your image and
grant the execution role `ecr:BatchGetImage`. Scan images with Amazon ECR
image scanning / Amazon Inspector (C02 skill 4.3.1).

### SageMaker Model object and inference pipelines

`CreateModel` = image + `ModelDataUrl` + execution role (+ env vars, VPC,
network isolation). An **inference pipeline** is a model with 2–15
containers executed in sequence on the same instance (e.g. a scikit-learn
preprocessing container → XGBoost model container → postprocessing), keeping
training and serving transforms identical.

### Versioning and rollback (skill 3.1)

Never overwrite artifacts: store each version under a unique S3 key and
register in the Model Registry; reference images by **digest**. Endpoint
updates create a new **endpoint configuration**; to roll back, update the
endpoint to the previous configuration (or rely on deployment guardrails'
automatic rollback — D3-L08).

### SageMaker Neo and edge **[C01-only skill]**

**SageMaker Neo** compiles trained models (TensorFlow, PyTorch, MXNet,
XGBoost, ONNX…) for specific target hardware (cloud instances such as
`ml_c5`, `ml_inf2`, or edge devices like ARM/NVIDIA Jetson), improving
latency and reducing memory. Edge fleets historically used SageMaker Edge
Manager (discontinued); today use AWS IoT Greengrass to deploy compiled
models to devices. C02 removed Neo from the skill list; know it for
interviews and legacy systems.

## 5. AWS service architecture

```
Training job ─► s3://…/model.tar.gz ──┐
ECR image (framework / LMI / BYOC) ───┼─► CreateModel (role, env, VPC, network isolation)
                                      ▼
                     CreateEndpointConfig (variants, instance type/count, data capture, KMS)
                                      ▼
                     CreateEndpoint ─► container: `serve` → :8080 /ping, /invocations
Client ─► sagemaker-runtime InvokeEndpoint (Content-Type, Accept; real-time payload < 6 MB, response within 60 s)
```

## 6. Python implementation

`inference.py` for a scikit-learn pipeline (lab code):

```python
import io, json, os
import joblib, numpy as np, pandas as pd

FEATURES = ["tenure_months", "monthly_fee", "usage_hours", "support_calls", "plan", "region", "channel"]

def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))

def input_fn(request_body, content_type):
    if content_type == "application/json":
        payload = json.loads(request_body)
        records = payload["instances"] if isinstance(payload, dict) else payload
        return pd.DataFrame(records, columns=FEATURES)
    if content_type == "text/csv":
        return pd.read_csv(io.StringIO(request_body), header=None, names=FEATURES)
    raise ValueError(f"Unsupported content type {content_type}")   # → HTTP 4xx/5xx

def predict_fn(data, model):
    return model.predict_proba(data)[:, 1]

def output_fn(prediction, accept):
    if accept in ("application/json", "*/*"):
        return json.dumps({"predictions": [round(float(p), 6) for p in prediction]})
    if accept == "text/csv":
        return "\n".join(str(float(p)) for p in prediction)
    raise ValueError(f"Unsupported accept type {accept}")
```

Packaging and deploying with the SDK:

```python
import tarfile
with tarfile.open("model.tar.gz", "w:gz") as tar:
    tar.add("output/model/model.joblib", arcname="model.joblib")
    tar.add("src/inference.py", arcname="code/inference.py")
    tar.add("src/requirements.txt", arcname="code/requirements.txt")

from sagemaker.sklearn.model import SKLearnModel
model = SKLearnModel(model_data=f"s3://{bucket}/models/churn/v3/model.tar.gz", role=role,
                     entry_point="inference.py", framework_version="1.2-1")
predictor = model.deploy(initial_instance_count=1, instance_type="ml.m5.large")
```

The lab also includes `serve.py`, a tiny standard-library HTTP server that
implements `/ping` and `/invocations` around these handlers so you can test
the contract locally with `curl` — exactly what the container does.

## 7. AWS CLI implementation

```bash
aws sagemaker create-model --model-name churn-v3 \
  --primary-container Image=<sklearn-image-uri>,ModelDataUrl=s3://<bucket>/models/churn/v3/model.tar.gz,Environment={SAGEMAKER_PROGRAM=inference.py,SAGEMAKER_SUBMIT_DIRECTORY=/opt/ml/model/code} \
  --execution-role-arn arn:aws:iam::<acct>:role/mla-academy-sagemaker
# BYOC: build, scan and push
aws ecr create-repository --repository-name mla-churn-inference --image-scanning-configuration scanOnPush=true
aws ecr get-login-password | docker login --username AWS --password-stdin <acct>.dkr.ecr.<region>.amazonaws.com
docker build -t mla-churn-inference . && docker tag mla-churn-inference <acct>.dkr.ecr.<region>.amazonaws.com/mla-churn-inference:1.0.0
docker push <acct>.dkr.ecr.<region>.amazonaws.com/mla-churn-inference:1.0.0
aws ecr describe-image-scan-findings --repository-name mla-churn-inference --image-id imageTag=1.0.0
# Invoke
aws sagemaker-runtime invoke-endpoint --endpoint-name churn --content-type text/csv --accept application/json \
  --body '12,39.0,20.5,1,standard,us-east,web' --cli-binary-format raw-in-base64-out out.json && cat out.json
```

## 8. Architecture diagram

```mermaid
flowchart LR
  ART[(model.tar.gz<br/>model + code/inference.py)] --> M[SageMaker Model]
  IMG[ECR image<br/>framework / BYOC] --> M
  M --> EC[Endpoint config<br/>variant, instance, KMS]
  EC --> EP[Endpoint]
  subgraph Container[Inference container :8080]
    PING[GET /ping] 
    INV[POST /invocations] --> IFN[input_fn] --> PFN[predict_fn] --> OFN[output_fn]
  end
  EP --> Container
  CLIENT[Client InvokeEndpoint] --> EP
```

## 9. Practical engineering scenario

A team's endpoint returns HTTP 500 after a "minor" retrain. Logs show
`ModuleNotFoundError: sklearn.ensemble._hist_gradient_boosting...` — the
model was pickled with scikit-learn 1.5 but the container runs 1.2.
**Fix:** pin the training and inference framework versions to the same
container version; record versions in the model package; add a CI test that
loads `model.tar.gz` in the target inference image and calls `/invocations`
with sample payloads before registering. Roll back by updating the endpoint
to the previous endpoint configuration.

## 10. Hands-on lab

`aws-ml-course lab D3-L01-LAB`:

1. Train and save a churn pipeline.
2. Package `model.tar.gz` with `code/inference.py` and inspect it.
3. Unit-test the four handler functions directly.
4. Start the local container-contract server (`src/serve.py`) and call
   `/ping` and `/invocations` with CSV and JSON payloads.
5. *(Optional `--aws`, billable ~$0.12/h until deleted)* deploy to a real-time
   endpoint, invoke, and delete it.

## 11. Common mistakes

- Saving the model to the wrong directory or forgetting `code/inference.py`.
- Version mismatch between training and inference containers.
- Loading the model inside `predict_fn` (per request) instead of `model_fn`.
- Not handling both `text/csv` and `application/json`, or ignoring `Accept`.
- Mutable image tags (`latest`) in production.
- Large preprocessing in Lambda in front of the endpoint instead of an
  inference pipeline.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Endpoint stuck `Creating` → `Failed` "did not pass the ping health check" | Server not on 8080, crash on startup, model load error | Check CloudWatch logs `/aws/sagemaker/Endpoints/<name>`; test locally |
| `ModelError` 4xx/5xx on invoke | Exception in input/predict/output functions | Log payloads; validate content types |
| `CannotStartContainerError` | Image architecture mismatch, missing `serve` | Build for linux/amd64 (or matching), implement `serve` |
| Slow first request | Model loading lazily, large model | Load in `model_fn`, larger instance, warm-up requests |

## 13. Certification examination questions

**Q1.** A custom inference container fails endpoint creation with a health
check error. What must the container implement?

A. An HTTP server on port 8080 responding to GET /ping and POST /invocations
B. A gRPC server on port 443
C. A Lambda handler named `handler`
D. An SSH server for SageMaker to connect to

<details><summary>Answer</summary>

**A.** That is the SageMaker hosting contract.
</details>

**Q2.** Preprocessing in scikit-learn and an XGBoost model must run behind
one endpoint with identical transforms to training. What should be used?

A. Two separate endpoints called sequentially by the client
B. A SageMaker inference pipeline with a preprocessing container followed by the XGBoost container
C. An AWS Glue job before every request
D. Batch Transform

<details><summary>Answer</summary>

**B.** Inference pipelines chain containers on the same instances behind a
single endpoint.
</details>

**Q3.** Where does SageMaker place the extracted contents of `model.tar.gz`
inside an inference container?

A. /opt/ml/input/data
B. /opt/ml/model
C. /tmp/model
D. /var/task

<details><summary>Answer</summary>

**B.** `/opt/ml/model`.
</details>

## 14. Knowledge assessment

1. Why load the model in `model_fn` rather than in `predict_fn`?
2. When is BYOC justified?
3. How do you roll back an endpoint to a previous model?

<details><summary>Model answers</summary>

1. `model_fn` runs once per worker at startup; loading per request adds huge
   latency and memory churn.
2. Unsupported frameworks/runtimes, custom serving stacks, or strict
   dependency/security requirements that framework containers can't meet.
3. Update the endpoint to the previous endpoint configuration (pointing to the
   prior model), or let deployment guardrails roll back automatically.
</details>

Interactive: `aws-ml-course quiz D3-L01`.

## 15. Key takeaways

- `model.tar.gz` → `/opt/ml/model`; code in `code/inference.py`.
- Contract: port 8080, `/ping`, `/invocations`.
- Prefer framework containers with handler functions; BYOC only when needed.
- Inference pipelines keep pre/post-processing identical to training.
- Version artifacts and images immutably; roll back via endpoint configs.

## 16. Official documentation and references

- Deploy models for inference: https://docs.aws.amazon.com/sagemaker/latest/dg/deploy-model.html
- Use your own inference code (container contract): https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html
- Inference pipelines: https://docs.aws.amazon.com/sagemaker/latest/dg/inference-pipelines.html
- SageMaker scikit-learn inference: https://sagemaker.readthedocs.io/en/stable/frameworks/sklearn/using_sklearn.html
- Amazon ECR image scanning: https://docs.aws.amazon.com/AmazonECR/latest/userguide/image-scanning.html
- SageMaker Neo: https://docs.aws.amazon.com/sagemaker/latest/dg/neo.html
