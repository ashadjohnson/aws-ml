# D4-L06 · Encryption with KMS, S3 Security, and Secrets Manager

> **Domain 4 · Task 4.3 Secure AWS resources (with Task 1.3 data compliance)** · ~60 minutes · Related: `D4-L07-LAB`, Project P5
> Exam scope: MLA-C02 and MLA-C01.

## 1. Lesson overview

Training data often contains personal or regulated information, and model
artifacts are intellectual property. This lesson covers encryption at rest
and in transit for every stage of the ML lifecycle: AWS KMS keys and key
policies, S3 encryption options and bucket policies, SageMaker volume and
output encryption, inter-container traffic encryption, encryption for
endpoints, Feature Store and Bedrock resources, storing credentials in AWS
Secrets Manager or Parameter Store, and discovering sensitive data with
Amazon Macie.

## 2. Learning objectives

1. Choose between SSE-S3, SSE-KMS (AWS managed vs customer managed key),
   DSSE-KMS and client-side encryption.
2. Write key policies and grants that let SageMaker roles use a customer
   managed key, and explain the S3 Bucket Key.
3. Configure encryption for SageMaker training/processing volumes and
   outputs, endpoint storage, data capture, Feature Store and inter-container
   traffic.
4. Enforce TLS and encryption with bucket policies, and protect data with
   versioning, Object Lock and Block Public Access.
5. Store and rotate secrets in Secrets Manager; detect PII with Macie.

## 3. Technical foundations

**S3 encryption at rest.**

| Option | Key control | Audit | Notes |
|---|---|---|---|
| SSE-S3 | AWS owned | No per-request key audit | Default for new objects |
| SSE-KMS with AWS managed key (`aws/s3`) | AWS managed | CloudTrail KMS events | Cannot change key policy; no cross-account |
| SSE-KMS with customer managed key (CMK) | You control key policy, rotation, disable/delete | CloudTrail | Needed for cross-account, fine-grained control |
| DSSE-KMS | Two layers of encryption | CloudTrail | Compliance requiring dual-layer |
| Client-side | You encrypt before upload | You | Data never in plaintext at AWS |

**S3 Bucket Keys** reduce KMS request costs (and throttling risk) for SSE-KMS
by using a bucket-level data key.

**KMS concepts.** Customer managed keys have a **key policy** (the primary
access control: without it allowing the account or role, IAM policies alone
do not work), optional **grants** (used by services such as SageMaker for
temporary delegated use), automatic **rotation** (yearly by default for
symmetric keys, configurable), **envelope encryption** (data keys encrypt
data; KMS key encrypts data keys), and multi-Region keys.

**In transit.** TLS for all AWS API calls and endpoint invocations; enforce
with `aws:SecureTransport` in bucket policies. For distributed training,
enable **inter-container traffic encryption**.

## 4. Detailed explanations

### Where SageMaker uses keys

| Resource | Parameter |
|---|---|
| Training/processing ML storage volumes | `VolumeKmsKeyId` / `volume_kms_key` |
| Training output and model artifacts in S3 | `OutputDataConfig.KmsKeyId` / `output_kms_key` |
| Endpoint ML storage | `EndpointConfig.KmsKeyId` |
| Async outputs, data capture | `AsyncInferenceConfig.OutputConfig.KmsKeyId`, `DataCaptureConfig.KmsKeyId` |
| Feature Store online/offline | `OnlineStoreConfig.SecurityConfig.KmsKeyId`, offline S3 key |
| Studio domain EFS volume | Domain `KmsKeyId` |
| Batch transform output | `TransformOutput.KmsKeyId` |
| Bedrock custom models, knowledge bases, agents, guardrails | Customer managed key options |

Some instance types with local NVMe instance storage encrypt it with a
hardware module; `VolumeKmsKeyId` applies to attached EBS volumes. Use the
`sagemaker:VolumeKmsKey` and `sagemaker:OutputKmsKey` condition keys to
enforce keys (D4-L05).

### A key policy for an ML project

```json
{
  "Sid": "AllowSageMakerExecRoleUse",
  "Effect": "Allow",
  "Principal": {"AWS": "arn:aws:iam::<acct>:role/mla-sagemaker-exec"},
  "Action": ["kms:Encrypt", "kms:Decrypt", "kms:ReEncrypt*", "kms:GenerateDataKey*", "kms:DescribeKey"],
  "Resource": "*"
},
{
  "Sid": "AllowGrantsForAWSResources",
  "Effect": "Allow",
  "Principal": {"AWS": "arn:aws:iam::<acct>:role/mla-sagemaker-exec"},
  "Action": ["kms:CreateGrant", "kms:ListGrants", "kms:RevokeGrant"],
  "Resource": "*",
  "Condition": {"Bool": {"kms:GrantIsForAWSResource": "true"}}
}
```

Keep the key administrators separate from key users, and include the
account root principal statement so the key cannot become unmanageable.

### Bucket protections for ML data

```json
{"Sid": "DenyInsecureTransport", "Effect": "Deny", "Principal": "*", "Action": "s3:*",
 "Resource": ["arn:aws:s3:::mla-data", "arn:aws:s3:::mla-data/*"],
 "Condition": {"Bool": {"aws:SecureTransport": "false"}}},
{"Sid": "DenyWrongKey", "Effect": "Deny", "Principal": "*", "Action": "s3:PutObject",
 "Resource": "arn:aws:s3:::mla-data/*",
 "Condition": {"StringNotEqualsIfExists": {"s3:x-amz-server-side-encryption-aws-kms-key-id": "<key-arn>"}}}
```

Plus: Block Public Access (account and bucket), versioning, MFA delete or
Object Lock for immutable audit data, access points per team, VPC endpoint
conditions (`aws:SourceVpce`), and S3 server access logs or CloudTrail data
events.

### Secrets

Never put database passwords or API tokens in code, notebooks, environment
variables in templates, or container images. Store them in **AWS Secrets
Manager** (automatic rotation with Lambda, cross-account via resource
policy, KMS encryption) or **SSM Parameter Store SecureString** (simpler, no
built-in rotation for arbitrary secrets). Grant
`secretsmanager:GetSecretValue` on the specific secret ARN to the role that
needs it, and retrieve at run time.

### Sensitive data discovery and minimisation

**Amazon Macie** scans S3 buckets for PII (names, addresses, credit card
numbers) and reports findings to Security Hub/EventBridge. Combine with data
minimisation: remove or tokenise direct identifiers before training,
pseudonymise IDs, and apply Comprehend PII detection or Glue sensitive-data
detection in preprocessing (D1-L08).

## 5. AWS service architecture

Raw data lands in a bucket encrypted with a project CMK (Bucket Key on),
policies enforcing TLS and the expected key, Block Public Access, and
versioning. Macie runs scheduled discovery jobs. Processing and training
jobs use the same CMK for volumes and outputs; endpoints use it for storage
and data capture. Database credentials for feature extraction are in Secrets
Manager with 30-day rotation. CloudTrail logs every KMS `Decrypt` for audit.

## 6. Python implementation

```python
import boto3
from sagemaker.estimator import Estimator

KEY = "arn:aws:kms:us-east-1:<acct>:key/<key-id>"
est = Estimator(image_uri="<image>", role="<exec-role>", instance_count=2, instance_type="ml.m5.xlarge",
                volume_kms_key=KEY, output_kms_key=KEY, output_path="s3://mla-data/models/",
                encrypt_inter_container_traffic=True, enable_network_isolation=True,
                subnets=["subnet-a", "subnet-b"], security_group_ids=["sg-123"])

# Retrieve a secret at run time (never log it)
def db_password(secret_id="mla/feature-db"):
    sm = boto3.client("secretsmanager")
    return sm.get_secret_value(SecretId=secret_id)["SecretString"]

# Check bucket default encryption and public access block
s3 = boto3.client("s3")
print(s3.get_bucket_encryption(Bucket="mla-data")["ServerSideEncryptionConfiguration"]["Rules"])
print(s3.get_public_access_block(Bucket="mla-data")["PublicAccessBlockConfiguration"])
```

## 7. AWS CLI implementation

```bash
aws kms create-key --description "mla project key" --tags TagKey=Project,TagValue=mla-academy
aws kms enable-key-rotation --key-id <key-id>
aws kms get-key-policy --key-id <key-id> --policy-name default

aws s3api put-bucket-encryption --bucket mla-data --server-side-encryption-configuration \
  '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"aws:kms","KMSMasterKeyID":"<key-arn>"},"BucketKeyEnabled":true}]}'
aws s3api put-public-access-block --bucket mla-data --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-versioning --bucket mla-data --versioning-configuration Status=Enabled

aws secretsmanager create-secret --name mla/feature-db --secret-string file://secret.json --kms-key-id <key-id>
aws secretsmanager rotate-secret --secret-id mla/feature-db --rotation-lambda-arn <arn> \
  --rotation-rules AutomaticallyAfterDays=30

aws macie2 create-classification-job --job-type ONE_TIME --name mla-pii-scan \
  --s3-job-definition '{"bucketDefinitions":[{"accountId":"<acct>","buckets":["mla-data"]}]}'
```

## 8. Architecture diagram

```mermaid
flowchart LR
  Src[Data sources] -- TLS --> S3[(S3 mla-data\nSSE-KMS CMK + Bucket Key)]
  KMS[KMS CMK\nkey policy + rotation] -.encrypts.-> S3
  Macie[Amazon Macie] -.scans.-> S3
  S3 --> TJ[Training job\nencrypted volume + output\ninter-container TLS]
  KMS -.-> TJ
  SM[Secrets Manager] -- GetSecretValue --> TJ
  TJ --> Art[(Model artifacts SSE-KMS)]
  Art --> EP[Endpoint\nKMS storage + data capture]
  CT[CloudTrail] -.logs Decrypt/GetSecretValue.-> KMS
```

## 9. Practical engineering scenario

A healthcare startup must show auditors that patient data used for
training is encrypted with keys it controls, that access is logged, and
that no one can read it over plain HTTP. The engineer creates a customer
managed key with rotation and a key policy allowing only the project's
execution roles, sets bucket default encryption with Bucket Key, adds the
TLS and wrong-key deny statements, enables Macie discovery, and passes
`volume_kms_key`, `output_kms_key` and inter-container encryption on every
job via a shared estimator factory. An SCP denies job creation without a
volume key. CloudTrail shows every `Decrypt` call by role, which satisfies
the audit evidence request.

## 10. Hands-on lab

`aws-ml-course lab D4-L07-LAB` statically checks a secure ML configuration
including KMS encryption on buckets, volumes, outputs and endpoints, TLS
enforcement in bucket policies, and Block Public Access. `aws-ml-course lab
D1-L01-LAB` (`--aws` step, after confirmation) uploads to an encrypted,
versioned bucket and shows the encryption headers.

## 11. Common mistakes

- Using the AWS managed `aws/s3` key and later needing cross-account access
  (its policy cannot be changed).
- Granting `kms:Decrypt` in IAM but not in the key policy.
- Forgetting `output_kms_key`, so model artifacts use only the bucket
  default (or not the required key).
- Storing secrets in notebook cells or container environment variables
  committed to Git.
- Scheduling a KMS key for deletion while data still depends on it
  (data becomes unrecoverable after the waiting period).
- High KMS request costs and throttling without S3 Bucket Keys.

## 12. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `KMS.AccessDeniedException` in training | Key policy or grant missing for execution role | Add role to key policy; allow `kms:CreateGrant` for AWS resources |
| S3 PutObject denied | Bucket policy requires a specific KMS key | Pass `ServerSideEncryption=aws:kms` and the correct key ID |
| `ThrottlingException` from KMS | Many small objects with SSE-KMS | Enable S3 Bucket Keys; batch objects |
| Secret rotation fails | Rotation Lambda can't reach DB or lacks permissions | VPC config/endpoints and IAM for rotation function |
| Cross-account read fails | Bucket policy allows but key policy doesn't | Add other account principal to key policy |

## 13. Certification examination questions

**Q1.** A company must control and audit the keys used to encrypt training
data in S3 and share the data with a second AWS account. Which encryption
should it use?

A. SSE-S3
B. SSE-KMS with the AWS managed key `aws/s3`
C. SSE-KMS with a customer managed key whose key policy allows the second account
D. No encryption with a bucket policy

<details><summary>Answer</summary>

**C.** Customer managed keys allow key policy changes for cross-account use
and provide CloudTrail auditing.
</details>

**Q2.** Distributed training across several instances must encrypt data
exchanged between the instances. Which setting is required?

A. `enable_network_isolation`
B. `encrypt_inter_container_traffic=True`
C. S3 Bucket Keys
D. `volume_kms_key`

<details><summary>Answer</summary>

**B.** Inter-container traffic encryption protects data between training
nodes.
</details>

**Q3.** A feature-engineering job needs a database password. What is the
MOST secure approach?

A. Hardcode the password in the processing script
B. Pass it as a hyperparameter
C. Store it in AWS Secrets Manager and grant the job role `GetSecretValue` on that secret
D. Save it in a public S3 bucket with a random name

<details><summary>Answer</summary>

**C.** Secrets Manager encrypts, controls access, audits and rotates secrets.
Hyperparameters are visible in job descriptions.
</details>

## 14. Knowledge assessment

1. Why can an IAM allow for `kms:Decrypt` still fail?
2. What does an S3 Bucket Key change?
3. List four SageMaker parameters that take KMS keys.

<details><summary>Model answers</summary>

1. The key policy must also allow it (directly or by delegating to IAM in
   the account); an explicit deny or missing grant blocks it.
2. S3 uses a bucket-level data key, reducing KMS API calls, cost and
   throttling for SSE-KMS.
3. `VolumeKmsKeyId`, `OutputDataConfig.KmsKeyId`, `EndpointConfig.KmsKeyId`,
   `DataCaptureConfig.KmsKeyId`, Feature Store `SecurityConfig.KmsKeyId`,
   Studio domain `KmsKeyId`.
</details>

Interactive: `aws-ml-course quiz D4-L06`.

## 15. Key takeaways

- Customer managed KMS keys for control, audit and cross-account access;
  key policy is the primary control.
- Encrypt every stage: S3, volumes, outputs, endpoints, data capture,
  Feature Store, inter-container traffic.
- Enforce TLS and keys with bucket policies; Block Public Access; versioning.
- Secrets in Secrets Manager with rotation; never in code or hyperparameters.
- Macie finds PII; minimise data before training.

## 16. Official documentation and references

- SageMaker data protection / encryption at rest: https://docs.aws.amazon.com/sagemaker/latest/dg/encryption-at-rest.html
- Inter-container traffic encryption: https://docs.aws.amazon.com/sagemaker/latest/dg/train-encrypt.html
- S3 server-side encryption: https://docs.aws.amazon.com/AmazonS3/latest/userguide/serv-side-encryption.html
- S3 Bucket Keys: https://docs.aws.amazon.com/AmazonS3/latest/userguide/bucket-key.html
- KMS key policies: https://docs.aws.amazon.com/kms/latest/developerguide/key-policies.html
- Secrets Manager: https://docs.aws.amazon.com/secretsmanager/latest/userguide/intro.html
- Amazon Macie: https://docs.aws.amazon.com/macie/latest/user/what-is-macie.html
