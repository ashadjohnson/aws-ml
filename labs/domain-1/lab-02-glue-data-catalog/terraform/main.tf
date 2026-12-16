# D1-L03-LAB [Advanced] - S3 data lake bucket, Glue database + crawler, Athena workgroup.
# Created only by `aws-ml-course lab run D1-L03-LAB --aws` after confirmation.
terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = { source = "hashicorp/aws", version = ">= 5.0" }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { Project = "mla-academy", ManagedBy = "aws-ml-course", Lab = "D1-L03-LAB" }
  }
}

variable "region" { type = string }
variable "prefix" { type = string }

data "aws_caller_identity" "me" {}

locals {
  bucket = "${var.prefix}-d1l03-${data.aws_caller_identity.me.account_id}-${var.region}"
  db     = replace("${var.prefix}_lake", "-", "_")
}

resource "aws_s3_bucket" "lake" {
  bucket        = local.bucket
  force_destroy = true # lab data only - lets `terraform destroy` remove the objects
}

resource "aws_s3_bucket_public_access_block" "lake" {
  bucket                  = aws_s3_bucket.lake.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "lake" {
  bucket = aws_s3_bucket.lake.id
  rule {
    apply_server_side_encryption_by_default { sse_algorithm = "aws:kms" }
    bucket_key_enabled = true
  }
}

resource "aws_glue_catalog_database" "lake" {
  name = local.db
}

resource "aws_iam_role" "crawler" {
  name = "${var.prefix}-d1l03-crawler"
  assume_role_policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{ Effect = "Allow", Principal = { Service = "glue.amazonaws.com" }, Action = "sts:AssumeRole" }]
  })
}

resource "aws_iam_role_policy_attachment" "glue_service" {
  role       = aws_iam_role.crawler.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSGlueServiceRole"
}

resource "aws_iam_role_policy" "read_lake" {
  name = "read-lake-prefix"
  role = aws_iam_role.crawler.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = ["s3:GetObject"], Resource = "${aws_s3_bucket.lake.arn}/curated/*" },
      { Effect = "Allow", Action = ["s3:ListBucket"], Resource = aws_s3_bucket.lake.arn }
    ]
  })
}

resource "aws_glue_crawler" "churn" {
  name          = "${var.prefix}-d1l03-churn"
  database_name = aws_glue_catalog_database.lake.name
  role          = aws_iam_role.crawler.arn
  s3_target { path = "s3://${aws_s3_bucket.lake.bucket}/curated/churn/" }
  schema_change_policy {
    update_behavior = "UPDATE_IN_DATABASE"
    delete_behavior = "LOG"
  }
}

resource "aws_athena_workgroup" "lab" {
  name          = "${var.prefix}-d1l03"
  force_destroy = true
  configuration {
    enforce_workgroup_configuration = true
    bytes_scanned_cutoff_per_query  = 104857600 # 100 MB: queries scanning more are cancelled
    result_configuration {
      output_location = "s3://${aws_s3_bucket.lake.bucket}/athena-results/"
      encryption_configuration { encryption_option = "SSE_S3" }
    }
  }
}

output "bucket" { value = aws_s3_bucket.lake.bucket }
output "database" { value = aws_glue_catalog_database.lake.name }
output "crawler" { value = aws_glue_crawler.churn.name }
output "workgroup" { value = aws_athena_workgroup.lab.name }
