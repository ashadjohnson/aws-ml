# D4-L07-LAB · Secure the ML network - VPC endpoints, isolation, encryption and bucket policies

A SageMaker workload is only as private as the network and keys around it. This lab describes an ML environment (VPC, security groups, training job, endpoint, notebook, Studio domain, data bucket) as JSON, and runs a validator that applies the rules the exam tests: no internet paths, the right VPC endpoints, network isolation, KMS everywhere, TLS-only and VPC-endpoint-only bucket access. You then check a real Terraform module against the same rules, and can deploy it [Advanced].

## Objectives

- Identify the network paths that let ML workloads reach the internet (public subnets, NAT, open security groups, notebook internet access)
- Choose the VPC endpoints a private SageMaker workload needs (S3 gateway; SageMaker API/runtime, STS, Logs, ECR, KMS interface)
- Require encryption at rest (KMS for volumes, artifacts, data capture) and in transit (TLS-only bucket policy, inter-container encryption)
- Restrict bucket access to a VPC endpoint with aws:SourceVpce
- Check a Terraform module against the same rules, and optionally deploy it

## Prerequisites

- Lessons D4-L07 and D4-L06 (and D4-L05)
- Optional AWS step: Terraform >= 1.5 and AWS credentials

## Packages

`none beyond the course; terraform (optional)`

## AWS permissions (optional AWS steps only)

- ec2:CreateVpc, ec2:CreateSubnet, ec2:CreateRouteTable, ec2:CreateSecurityGroup, ec2:CreateVpcEndpoint, ec2:CreateFlowLogs and the matching Delete*/Describe*
- kms:CreateKey, kms:CreateAlias, kms:ScheduleKeyDeletion, kms:EnableKeyRotation
- s3:CreateBucket, s3:PutBucketPolicy, s3:PutEncryptionConfiguration, s3:PutBucketPublicAccessBlock, s3:DeleteBucket
- logs:CreateLogGroup, logs:DeleteLogGroup; iam:CreateRole, iam:PutRolePolicy, iam:PassRole, iam:DeleteRole

## Files

| File | Purpose |
|---|---|
| `config/insecure.json` | The environment as found: public subnet, NAT, open security group, notebook with internet access, no KMS, public-capable bucket |
| `config/secure.json` | The hardened environment: private subnets, 8 endpoints, scoped security groups, isolation, KMS, TLS + SourceVpce bucket policy |
| `src/network_validator.py` | 22 rule checks (NET, SG, SM, S3 families) with ERROR/WARNING severities; `--practice` mode |
| `terraform/main.tf` | [Advanced] Private VPC, S3 gateway + 7 interface endpoints, security groups, KMS key with rotation, bucket, flow logs |
| `src/tf_check.py` | Static checks of main.tf with the same rules; `terraform validate` when Terraform is installed |
| `src/deploy_aws.py, src/destroy_aws.py` | [AWS, billable] apply / destroy |
| `validate.py` | Checks findings on both configs and the Terraform rules |

## Configuration

The practice step copies config/insecure.json to `output/my_config.json` once; edit that file and rerun `aws-ml-course lab run D4-L07-LAB --step 3` to see your progress. Terraform uses `AWS_REGION`, `MLA_RESOURCE_PREFIX` and `-var az_count=2` for two AZs (doubles endpoint cost).

## Steps

| # | Step | Command | Where |
|---|---|---|---|
| 1 | Validate the environment as found (expect many findings) | `python src/network_validator.py config/insecure.json --expect-findings` | local |
| 2 | Validate the hardened environment (expect none) | `python src/network_validator.py config/secure.json` | local |
| 3 | Practice: fix your copy of the insecure config (output/my_config.json) and rerun this step | `python src/network_validator.py --practice` | local |
| 4 | Check the Terraform module with the same rules | `python src/tf_check.py` | local |
| 5 | [Advanced] Deploy the private ML network with Terraform | `python src/deploy_aws.py` | AWS, billable |

## Run it

```bash
aws-ml-course lab D4-L07-LAB                 # overview
aws-ml-course lab run D4-L07-LAB             # local steps
aws-ml-course lab run D4-L07-LAB --step 2    # one step
aws-ml-course lab validate D4-L07-LAB
aws-ml-course lab run D4-L07-LAB --aws       # include AWS steps (asks you to type 'yes')
```

Scripts can also be run directly from this directory with the course's Python (`uv run python src/<script>.py`).

## Walkthrough

1. **Find the internet paths.** Public subnets, a NAT gateway, 0.0.0.0/0 ingress, `DirectInternetAccess: Enabled` and Studio `PublicInternetOnly` each give data a way out. `EnableNetworkIsolation` closes the last one: the training container cannot make outbound calls even inside your VPC.
2. **Endpoints replace NAT.** A training job in a private subnet needs S3 (gateway endpoint, free), the SageMaker API and runtime, STS, CloudWatch Logs, ECR API + DKR (to pull images) and KMS (interface endpoints, with private DNS so SDKs resolve to them).
3. **Encryption.** Training: `VolumeKmsKey`, `OutputDataConfig.KmsKeyId`, and `EnableInterContainerTrafficEncryption` for distributed jobs. Endpoints: `KmsKeyId` on the endpoint config and on data capture. Bucket: SSE-KMS by default plus a Deny on `aws:SecureTransport = false`.
4. **Bucket policy.** `aws:SourceVpce` restricts access to requests through your endpoint. The secure config exempts a break-glass role; the Terraform module limits the Deny to object reads/writes so you can still manage and destroy the bucket. Both are ways to avoid locking yourself out.
5. **Terraform.** `tf_check.py` confirms the module has no IGW/NAT, no 0.0.0.0/0, every required endpoint, rotation on the KMS key, Block Public Access and both bucket-policy conditions.

Exam angles: gateway vs interface endpoints (S3/DynamoDB gateway is free); network isolation vs VPC mode; KMS key policies and grants; SageMaker Studio VpcOnly mode; flow logs for audit.

## Expected output

insecure.json: 11 errors and 11 warnings across VPC, security groups, training job, endpoint, notebook, Studio and bucket.
secure.json: 0 errors, 0 warnings.
Practice: progress line "fixed N of 22 findings" (ungraded).
Terraform module: all 10 static rules PASS; terraform validate runs only if Terraform is installed.

## Validation

`aws-ml-course lab validate D4-L07-LAB` runs `python validate.py`, which checks:

- The validator catches missing endpoints, an open security group, notebook internet access, missing KMS keys, missing TLS enforcement and Studio not VpcOnly in insecure.json
- secure.json has no findings
- The Terraform module passes all 10 static rules
- Practice progress is reported but not graded

## Exercises

1. Fix output/my_config.json until the practice step reports 0 remaining. Which single change removed the most findings?
2. Remove the `kms` interface endpoint from config/secure.json. The validator still passes: should it? Add a rule that requires it when any KMS key is configured.
3. Add a SageMaker Feature Store runtime endpoint to the Terraform module. What is its service name?
4. Why does the module allow egress to the S3 prefix list on 443 instead of 0.0.0.0/0?

## Troubleshooting

| Problem | Fix |
|---|---|
| Practice step keeps reporting the same findings | You edited config/insecure.json; edit output/my_config.json instead (or delete it to start over) |
| `terraform validate: skipped` | Install Terraform 1.5+ with registry access; the static checks still run |
| AccessDenied on S3 after deploying | Requests from outside the VPC endpoint are denied by design; run them from inside the VPC or remove the Deny temporarily |
| Training job stuck in Starting in the private VPC | An endpoint is missing (usually ecr.dkr, logs or sts) or its security group does not allow 443 from the job |
| "Refusing to call AWS without confirmation" | Run AWS steps through `aws-ml-course lab run D4-L07-LAB --aws` or from an interactive terminal |

## Cleanup

```bash
aws-ml-course lab cleanup D4-L07-LAB         # local: python -m aws_ml_course.labkit clean terraform/.terraform terraform/terraform.tfstate terraform/terraform.tfstate.backup terraform/.terraform.lock.hcl
aws-ml-course lab cleanup D4-L07-LAB --aws   # AWS: deletes what the AWS steps created (type 'delete')
```

**Cost:** Local steps are free. The [Advanced] deployment bills about $0.01 per hour for each of the 7 interface endpoints per AZ (about $0.07/hour, $50/month with one AZ) plus $1/month for the KMS key; the S3 gateway endpoint is free. Destroy it as soon as you are done with `aws-ml-course lab cleanup D4-L07-LAB --aws`.
