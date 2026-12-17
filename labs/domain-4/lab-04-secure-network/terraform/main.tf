# [Advanced] D4-L07-LAB: a private network for SageMaker workloads.
# No internet gateway, no NAT: private subnets reach AWS services only through VPC endpoints.
# COST: each interface endpoint costs about $0.01 per hour per AZ (7 endpoints x az_count AZs) plus data
# processing. With the default az_count = 1 that is about $0.07/hour (~$50/month) until you destroy it.
terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = { source = "hashicorp/aws", version = ">= 5.0" }
  }
}

provider "aws" {
  region = var.region
  default_tags { tags = { Project = "mla-academy", ManagedBy = "aws-ml-course", Lab = "D4-L07-LAB" } }
}

variable "region" { type = string }
variable "prefix" { type = string }
variable "az_count" {
  type    = number
  default = 1
}

locals {
  interface_endpoints = ["sagemaker.api", "sagemaker.runtime", "sts", "logs", "ecr.api", "ecr.dkr", "kms"]
}

data "aws_availability_zones" "available" { state = "available" }
data "aws_caller_identity" "me" {}

resource "aws_vpc" "ml" {
  cidr_block           = "10.20.0.0/16"
  enable_dns_support   = true
  enable_dns_hostnames = true # required for interface endpoint private DNS
  tags                 = { Name = "${var.prefix}-ml-vpc" }
}

resource "aws_subnet" "private" {
  count             = var.az_count
  vpc_id            = aws_vpc.ml.id
  cidr_block        = cidrsubnet(aws_vpc.ml.cidr_block, 8, count.index)
  availability_zone = data.aws_availability_zones.available.names[count.index]
  tags              = { Name = "${var.prefix}-private-${count.index}" }
}

resource "aws_route_table" "private" {
  vpc_id = aws_vpc.ml.id # no 0.0.0.0/0 route: there is no internet path
}

resource "aws_route_table_association" "private" {
  count          = var.az_count
  subnet_id      = aws_subnet.private[count.index].id
  route_table_id = aws_route_table.private.id
}

# ---------- Security groups ----------
resource "aws_security_group" "training" {
  name        = "${var.prefix}-training"
  description = "SageMaker training and processing jobs"
  vpc_id      = aws_vpc.ml.id
}

resource "aws_security_group" "endpoints" {
  name        = "${var.prefix}-vpc-endpoints"
  description = "Interface endpoints accept HTTPS from ML workloads only"
  vpc_id      = aws_vpc.ml.id
}

resource "aws_vpc_security_group_ingress_rule" "endpoints_from_training" {
  security_group_id            = aws_security_group.endpoints.id
  referenced_security_group_id = aws_security_group.training.id
  ip_protocol                  = "tcp"
  from_port                    = 443
  to_port                      = 443
}

resource "aws_vpc_security_group_ingress_rule" "training_self" {
  security_group_id            = aws_security_group.training.id
  referenced_security_group_id = aws_security_group.training.id
  ip_protocol                  = "-1" # distributed training nodes talk to each other
}

resource "aws_vpc_security_group_egress_rule" "training_self" {
  security_group_id            = aws_security_group.training.id
  referenced_security_group_id = aws_security_group.training.id
  ip_protocol                  = "-1"
}

resource "aws_vpc_security_group_egress_rule" "training_to_endpoints" {
  security_group_id            = aws_security_group.training.id
  referenced_security_group_id = aws_security_group.endpoints.id
  ip_protocol                  = "tcp"
  from_port                    = 443
  to_port                      = 443
}

resource "aws_vpc_security_group_egress_rule" "training_to_s3" {
  security_group_id = aws_security_group.training.id
  prefix_list_id    = aws_vpc_endpoint.s3.prefix_list_id
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
}

# ---------- VPC endpoints ----------
resource "aws_vpc_endpoint" "s3" {
  vpc_id            = aws_vpc.ml.id
  service_name      = "com.amazonaws.${var.region}.s3"
  vpc_endpoint_type = "Gateway" # free
  route_table_ids   = [aws_route_table.private.id]
}

resource "aws_vpc_endpoint" "interface" {
  for_each            = toset(local.interface_endpoints)
  vpc_id              = aws_vpc.ml.id
  service_name        = "com.amazonaws.${var.region}.${each.value}"
  vpc_endpoint_type   = "Interface"
  private_dns_enabled = true
  subnet_ids          = aws_subnet.private[*].id
  security_group_ids  = [aws_security_group.endpoints.id]
}

# ---------- Encryption ----------
resource "aws_kms_key" "ml" {
  description             = "${var.prefix} ML data, volumes and artifacts"
  enable_key_rotation     = true
  deletion_window_in_days = 7
}

resource "aws_kms_alias" "ml" {
  name          = "alias/${var.prefix}-ml"
  target_key_id = aws_kms_key.ml.key_id
}

# ---------- Data bucket ----------
resource "aws_s3_bucket" "data" {
  bucket        = "${var.prefix}-secure-data-${data.aws_caller_identity.me.account_id}"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "data" {
  bucket                  = aws_s3_bucket.data.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "data" {
  bucket = aws_s3_bucket.data.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm     = "aws:kms"
      kms_master_key_id = aws_kms_key.ml.arn
    }
    bucket_key_enabled = true
  }
}

resource "aws_s3_bucket_policy" "data" {
  bucket     = aws_s3_bucket.data.id
  depends_on = [aws_s3_bucket_public_access_block.data]
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Sid      = "DenyInsecureTransport", Effect = "Deny", Principal = "*", Action = "s3:*",
        Resource = [aws_s3_bucket.data.arn, "${aws_s3_bucket.data.arn}/*"],
      Condition = { Bool = { "aws:SecureTransport" = "false" } } },
      # Object reads/writes only through the VPC endpoint. Bucket management (and terraform destroy) still works.
      { Sid      = "DenyDataAccessOutsideVpce", Effect = "Deny", Principal = "*", Action = ["s3:GetObject", "s3:PutObject"],
        Resource = "${aws_s3_bucket.data.arn}/*",
      Condition = { StringNotEquals = { "aws:SourceVpce" = aws_vpc_endpoint.s3.id } } }
    ]
  })
}

# ---------- Flow logs ----------
resource "aws_cloudwatch_log_group" "flow" {
  name              = "/mla/${var.prefix}/vpc-flow-logs"
  retention_in_days = 7
}

resource "aws_iam_role" "flow" {
  name = "${var.prefix}-vpc-flow-logs"
  assume_role_policy = jsonencode({ Version = "2012-10-17", Statement = [{ Effect = "Allow",
  Principal = { Service = "vpc-flow-logs.amazonaws.com" }, Action = "sts:AssumeRole" }] })
}

resource "aws_iam_role_policy" "flow" {
  role = aws_iam_role.flow.id
  policy = jsonencode({ Version = "2012-10-17", Statement = [{ Effect = "Allow",
    Action = ["logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"],
  Resource = "${aws_cloudwatch_log_group.flow.arn}:*" }] })
}

resource "aws_flow_log" "vpc" {
  vpc_id          = aws_vpc.ml.id
  traffic_type    = "ALL"
  log_destination = aws_cloudwatch_log_group.flow.arn
  iam_role_arn    = aws_iam_role.flow.arn
}

output "vpc_id" { value = aws_vpc.ml.id }
output "private_subnet_ids" { value = aws_subnet.private[*].id }
output "training_security_group_id" { value = aws_security_group.training.id }
output "kms_key_arn" { value = aws_kms_key.ml.arn }
output "bucket" { value = aws_s3_bucket.data.bucket }
output "s3_endpoint_id" { value = aws_vpc_endpoint.s3.id }
