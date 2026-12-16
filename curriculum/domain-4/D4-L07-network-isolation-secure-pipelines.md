# D4-L07 · Network Isolation, VPC Endpoints, and Secure ML Pipelines

> **Domain 4 · Task 4.3 Secure AWS resources** · ~75 minutes · Related: `D4-L07-LAB`, Project P5
> Exam scope: MLA-C02 and MLA-C01. Code and image scanning (CodeGuru Security, Amazon Inspector) is emphasised in C02.

## 1. Lesson overview

By default, SageMaker jobs and endpoints run in AWS-managed networks with
internet access. Regulated workloads need training data and inference
traffic to stay on private networks, and model containers that cannot
exfiltrate data. This lesson covers running SageMaker AI in your VPC,
network isolation mode, VPC interface and gateway endpoints (AWS
PrivateLink), Studio in VPC-only mode, security groups, endpoint policies,
private access to Bedrock, and securing the CI/CD path (image scanning,
code scanning, signed artifacts).

## 2. Learning objectives

1. Configure training, processing and endpoints with `VpcConfig` (private
   subnets and security groups) and explain the ENIs SageMaker creates.
2. Distinguish VPC attachment from **network isolation** (`EnableNetworkIsolation`).
3. Choose the VPC endpoints an isolated ML workload needs and restrict them
   with endpoint policies.
4. Configure Studio in VPC-only mode and private access to the SageMaker and
   Bedrock APIs.
5. Secure ML pipelines with image and code scanning, least-privilege
   pipeline roles, and approval gates.

## 3. Technical foundations

**VPC attachment.** With `VpcConfig`, SageMaker creates elastic network
interfaces (ENIs) in your private subnets. Traffic from the container to
S3, ECR or other services follows your VPC routing: through VPC endpoints,
or a NAT gateway if allowed. Security groups control it. For distributed
training, the security group must allow inbound traffic from itself (nodes
talk to each other).

**Network isolation** (`EnableNetworkIsolation=True`) blocks all network
access from the container, including to S3 or the internet. SageMaker
itself still downloads input data and model artifacts and uploads outputs
on the container's behalf. Use it for third-party or untrusted algorithms
(for example AWS Marketplace models) and strict exfiltration protection.
Some features (custom code calling other services at runtime) don't work
under isolation.

**VPC endpoints.**

| Type | Services | Notes |
|---|---|---|
| Gateway endpoint | S3, DynamoDB | Route table entry; no hourly charge |
| Interface endpoint (PrivateLink) | SageMaker API (`sagemaker.api`), runtime (`sagemaker.runtime`), Studio, Feature Store runtime, ECR (`ecr.api`, `ecr.dkr`), CloudWatch Logs, monitoring, STS, KMS, Secrets Manager, Bedrock (`bedrock`, `bedrock-runtime`, `bedrock-agent-runtime`), Glue, Athena, … | ENI per AZ; private DNS; hourly + data charge |

**Endpoint policies** restrict which principals, actions and resources can
be used through an endpoint (for example only the company's buckets via the
S3 gateway endpoint), and bucket policies can require
`aws:SourceVpce`.

## 4. Detailed explanations

### A private training job checklist

- Private subnets in at least two AZs, no internet gateway route.
- S3 gateway endpoint with a policy limited to the project buckets.
- Interface endpoints: ECR API + ECR DKR (pull image), CloudWatch Logs
  (logs), STS (credentials in some SDK paths), KMS (encryption), SageMaker
  API (if the job calls SageMaker), Secrets Manager (if needed).
- Security group: egress to the endpoints (HTTPS 443) and self-referencing
  rules for distributed training.
- Execution role allows `ec2:CreateNetworkInterface`, `DescribeSubnets`,
  `DescribeSecurityGroups`, etc. (included in the SageMaker managed policies).
- Enforce with SCP/IAM `sagemaker:VpcSubnets` and `sagemaker:VpcSecurityGroupIds`
  conditions (D4-L05).

### Studio in VPC-only mode

The domain is created with `AppNetworkAccessType=VpcOnly`; all Studio
traffic goes through your VPC. Without the required interface endpoints (or
NAT), notebooks cannot reach SageMaker APIs or install packages. Use a
private package mirror (CodeArtifact with an interface endpoint) for pip.
Access to Studio itself can be restricted to a VPC endpoint with a
`aws:SourceVpce` condition on `CreatePresignedDomainUrl`.

### Inference privately

- Clients inside the VPC call `sagemaker-runtime` via an interface endpoint;
  the endpoint's model containers run with `VpcConfig` to reach private
  feature stores or databases.
- Expose to external clients through API Gateway (private integration or
  Lambda) with authentication, WAF and throttling – not by making the
  endpoint public (SageMaker endpoints require SigV4-signed IAM calls).
- Bedrock: create interface endpoints for `bedrock-runtime` and
  `bedrock-agent-runtime` so prompts and responses do not traverse the
  internet; use endpoint policies to allow only specific models.

### Securing the ML supply chain

| Risk | Control |
|---|---|
| Vulnerable base images | Amazon Inspector enhanced scanning of ECR images; rebuild regularly |
| Vulnerable code or secrets in code | Amazon CodeGuru Security / Inspector code scanning in CI; secret scanning |
| Tampered model artifacts | S3 versioning + Object Lock, checksums in model registry, signed container images (AWS Signer / Notation) |
| Untrusted pickles/models | Load only from your registry; prefer safe formats (safetensors); network isolation for third-party models |
| Over-privileged pipeline roles | Separate build/deploy roles; deploy role only in prod account |
| Unreviewed deployment | Manual approval, change sets, guardrails |

## 5. AWS service architecture

An ML VPC has private subnets in three AZs, an S3 gateway endpoint and
interface endpoints for SageMaker API/runtime, Studio, ECR, CloudWatch Logs,
STS, KMS, Secrets Manager and Bedrock runtime. Studio runs in VPC-only mode.
Training and endpoints use `VpcConfig` and KMS keys; third-party models use
network isolation. Bucket policies require `aws:SourceVpce`. ECR images are
scanned by Inspector; CI runs code scanning. VPC Flow Logs and CloudTrail
provide audit trails.

## 6. Python implementation

Static checks for a network configuration (the lab's validator extends this
and reads a JSON/Terraform-like description):

```python
REQUIRED_INTERFACE = {"sagemaker.api", "sagemaker.runtime", "ecr.api", "ecr.dkr", "logs", "sts", "kms"}

def check_network(cfg: dict) -> list[str]:
    problems = []
    for s in cfg["subnets"]:
        if s.get("map_public_ip") or s.get("route_to_igw"):
            problems.append(f"subnet {s['id']} is public")
    eps = {e["service"] for e in cfg["vpc_endpoints"] if e["type"] == "Interface"}
    if missing := REQUIRED_INTERFACE - eps:
        problems.append(f"missing interface endpoints: {sorted(missing)}")
    if not any(e["service"] == "s3" and e["type"] == "Gateway" for e in cfg["vpc_endpoints"]):
        problems.append("missing S3 gateway endpoint")
    for sg in cfg["security_groups"]:
        for rule in sg["ingress"]:
            if rule.get("cidr") == "0.0.0.0/0":
                problems.append(f"{sg['id']}: ingress open to the internet")
    for job in cfg.get("training_jobs", []):
        if not job.get("vpc_config"):
            problems.append(f"job {job['name']} not attached to VPC")
        if job.get("third_party") and not job.get("network_isolation"):
            problems.append(f"job {job['name']}: third-party algorithm without network isolation")
    return problems
```

Configuring a job (SageMaker SDK):

```python
from sagemaker.estimator import Estimator
est = Estimator(image_uri="<image>", role="<role>", instance_count=2, instance_type="ml.m5.xlarge",
                subnets=["subnet-private-a", "subnet-private-b"], security_group_ids=["sg-training"],
                enable_network_isolation=True, encrypt_inter_container_traffic=True,
                volume_kms_key="<key-arn>", output_kms_key="<key-arn>")
```

## 7. AWS CLI implementation

```bash
aws ec2 create-vpc-endpoint --vpc-id <vpc> --vpc-endpoint-type Gateway \
  --service-name com.amazonaws.us-east-1.s3 --route-table-ids <rtb> --policy-document file://s3-endpoint-policy.json
for svc in sagemaker.api sagemaker.runtime ecr.api ecr.dkr logs sts kms bedrock-runtime; do
  aws ec2 create-vpc-endpoint --vpc-id <vpc> --vpc-endpoint-type Interface \
    --service-name com.amazonaws.us-east-1.$svc --subnet-ids <a> <b> \
    --security-group-ids <sg-endpoints> --private-dns-enabled
done

aws sagemaker describe-training-job --training-job-name <job> \
  --query '{vpc:VpcConfig,iso:EnableNetworkIsolation,ict:EnableInterContainerTrafficEncryption}'
aws sagemaker describe-domain --domain-id <id> --query 'AppNetworkAccessType'
aws inspector2 list-findings --filter-criteria '{"ecrImageRepositoryName":[{"comparison":"EQUALS","value":"mla-inference"}]}'
```

## 8. Architecture diagram

```mermaid
flowchart TB
  subgraph VPC[ML VPC - private subnets only]
    Studio[Studio VPC-only]
    TJ[Training job ENIs\nSG self-referencing]
    EP[Endpoint ENIs]
    IE[Interface endpoints:\nSageMaker API/runtime, ECR, Logs, STS, KMS, Bedrock]
    GW[S3 gateway endpoint\nendpoint policy]
  end
  Studio --> IE
  TJ --> GW --> S3[(S3 buckets\naws:SourceVpce policy)]
  TJ --> IE
  EP --> IE
  CI[CI: code scan] --> ECR[(ECR + Inspector scan)] --> TJ
  ISO[Third-party model\nnetwork isolation] -.no network.-> X((blocked))
```

## 9. Practical engineering scenario

A bank's security team requires that training data never traverses the
internet and that a vendor's Marketplace algorithm cannot send data out.
The engineer creates private subnets with no NAT, an S3 gateway endpoint
limited to the training buckets, and interface endpoints for ECR, Logs,
STS, KMS and SageMaker. Bucket policies deny access unless
`aws:SourceVpce` matches. The vendor algorithm runs with
`EnableNetworkIsolation=True`. Studio moves to VPC-only mode with
CodeArtifact for packages. An SCP denies job creation without VPC config.
The first training job fails with "unable to pull image" – the `ecr.dkr`
endpoint's security group did not allow 443 from the training security
group – which is fixed and added to the lab checklist.

## 10. Hands-on lab

`aws-ml-course lab D4-L07-LAB`:

1. Loads `config/insecure.json` and `config/secure.json` network/security
   descriptions and runs the validator (public subnets, missing endpoints,
   open security groups, jobs without VPC/isolation/KMS, bucket policies
   without TLS or `aws:SourceVpce`).
2. You fix the insecure configuration until validation passes.
3. Reads the `terraform/` module (VPC, endpoints, security groups) and
   checks it with the same rules; runs `terraform validate` only if
   Terraform is installed [Advanced].
4. Optional AWS step (confirmation required; VPC interface endpoints are
   billable hourly): applies the Terraform module; cleanup destroys it.

## 11. Common mistakes

- Attaching a job to a VPC without S3/ECR endpoints or NAT, so it cannot
  download data or images.
- Missing the self-referencing security group rule for distributed training.
- Believing network isolation removes the need for S3 access in the role
  (SageMaker still uses the role to fetch data).
- Interface endpoint security groups that don't allow 443 from workloads.
- Exposing inference via a public, unauthenticated proxy.
- Scanning images once instead of continuously.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ClientError: unable to pull image` | No ECR API/DKR endpoints or S3 gateway (image layers come from S3) | Add endpoints; allow 443 |
| Training hangs at data download | No route to S3 | S3 gateway endpoint on the subnet route tables |
| No CloudWatch logs from job | Missing `logs` endpoint | Add the interface endpoint |
| Distributed training stalls | Security group blocks node-to-node traffic | Self-referencing inbound rule |
| Studio can't open notebook in VPC-only | Missing Studio/SageMaker API endpoints or DNS | Add endpoints with private DNS |
| Calls blocked by bucket policy | `aws:SourceVpce` condition mismatch | Use the right endpoint ID or allow through it |

## 13. Certification examination questions

**Q1.** A training job runs a third-party algorithm. The company must ensure
the container cannot make any outbound network calls. What should be
configured?

A. Private subnets only
B. `EnableNetworkIsolation=True` on the training job
C. A NAT gateway with a deny list
D. S3 Block Public Access

<details><summary>Answer</summary>

**B.** Network isolation blocks all container network access while SageMaker
handles data and artifact transfer.
</details>

**Q2.** Training jobs in private subnets without internet access fail to read
data from S3. What is the MOST cost-effective fix?

A. Add a NAT gateway
B. Add an S3 gateway VPC endpoint to the subnets' route tables
C. Make the subnets public
D. Copy the data to EFS

<details><summary>Answer</summary>

**B.** Gateway endpoints for S3 are free of hourly charges and keep traffic
private.
</details>

**Q3.** An application in a VPC must call Amazon Bedrock without traffic
going over the internet, and only one model may be called. What should the
engineer do? (Choose TWO.)

A. Create an interface VPC endpoint for `bedrock-runtime`
B. Attach an endpoint policy (and IAM policy) allowing `bedrock:InvokeModel` only on that model
C. Use a public NAT gateway
D. Use an S3 gateway endpoint
E. Disable TLS

<details><summary>Answer</summary>

**A, B.** PrivateLink keeps traffic private; endpoint and IAM policies limit
the model.
</details>

## 14. Knowledge assessment

1. What is the difference between `VpcConfig` and network isolation?
2. Which endpoints does a VPC-attached training job need at minimum to pull
   its image and write logs?
3. Name two supply-chain controls for ML containers.

<details><summary>Model answers</summary>

1. `VpcConfig` places the container's ENIs in your VPC so traffic follows
   your network controls; network isolation removes all network access from
   the container.
2. ECR API, ECR DKR, S3 gateway (image layers), CloudWatch Logs (and often
   STS/KMS).
3. Amazon Inspector image scanning, code scanning in CI, signed images,
   versioned/immutable artifacts with checksums, approval gates.
</details>

Interactive: `aws-ml-course quiz D4-L07`.

## 15. Key takeaways

- `VpcConfig` + private subnets + VPC endpoints keep ML traffic private.
- Network isolation blocks container network access entirely.
- S3 gateway endpoint (free) + interface endpoints for SageMaker, ECR,
  Logs, STS, KMS, Bedrock; restrict with endpoint and bucket policies.
- Studio VPC-only mode needs endpoints and a private package source.
- Secure the supply chain: scan code and images, sign and version artifacts.

## 16. Official documentation and references

- Give SageMaker training jobs access to your VPC: https://docs.aws.amazon.com/sagemaker/latest/dg/train-vpc.html
- Network isolation: https://docs.aws.amazon.com/sagemaker/latest/dg/mkt-algo-model-internet-free.html
- Interface VPC endpoints for SageMaker: https://docs.aws.amazon.com/sagemaker/latest/dg/interface-vpc-endpoint.html
- Studio in VPC-only mode: https://docs.aws.amazon.com/sagemaker/latest/dg/studio-updated-and-internet-access.html
- Bedrock interface endpoints: https://docs.aws.amazon.com/bedrock/latest/userguide/vpc-interface-endpoints.html
- S3 gateway endpoints: https://docs.aws.amazon.com/vpc/latest/privatelink/vpc-endpoints-s3.html
- Amazon Inspector ECR scanning: https://docs.aws.amazon.com/inspector/latest/user/scanning-ecr.html
- Amazon CodeGuru Security: https://docs.aws.amazon.com/codeguru/latest/security-ug/what-is-codeguru-security.html
