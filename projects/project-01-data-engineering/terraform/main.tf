# [Advanced] P1: S3 data lake zones, ingestion validator Lambda on raw/, Glue database, Athena workgroup.
# Idle cost is effectively zero; Lambda, S3 and Athena charges for the project's small data are cents.
terraform {
  required_version = ">= 1.5"
  required_providers {
    aws     = { source = "hashicorp/aws", version = ">= 5.0" }
    archive = { source = "hashicorp/archive", version = ">= 2.4" }
  }
}

provider "aws" {
  region = var.region
  default_tags { tags = { Project = "mla-academy", ManagedBy = "aws-ml-course", Capstone = "P1" } }
}

variable "region" { type = string }
variable "prefix" { type = string }

data "aws_caller_identity" "me" {}

resource "aws_s3_bucket" "lake" {
  bucket        = "${var.prefix}-p1-lake-${data.aws_caller_identity.me.account_id}"
  force_destroy = true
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

# ---------- Ingestion validator ----------
data "archive_file" "validator" {
  type        = "zip"
  source_file = "${path.module}/../src/lambda_validate.py"
  output_path = "${path.module}/.build/lambda_validate.zip"
}

resource "aws_iam_role" "validator" {
  name = "${var.prefix}-p1-validator"
  assume_role_policy = jsonencode({ Version = "2012-10-17", Statement = [{ Effect = "Allow",
  Principal = { Service = "lambda.amazonaws.com" }, Action = "sts:AssumeRole" }] })
}

resource "aws_iam_role_policy" "validator" {
  role = aws_iam_role.validator.id
  policy = jsonencode({ Version = "2012-10-17", Statement = [
    { Effect = "Allow", Action = ["s3:GetObject"], Resource = "${aws_s3_bucket.lake.arn}/raw/*" },
    { Effect = "Allow", Action = ["s3:PutObject"], Resource = ["${aws_s3_bucket.lake.arn}/validated/*", "${aws_s3_bucket.lake.arn}/quarantine/*"] },
  { Effect = "Allow", Action = ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"], Resource = "*" }] })
}

resource "aws_lambda_function" "validator" {
  function_name    = "${var.prefix}-p1-validate-raw"
  role             = aws_iam_role.validator.arn
  runtime          = "python3.12"
  handler          = "lambda_validate.handler"
  filename         = data.archive_file.validator.output_path
  source_code_hash = data.archive_file.validator.output_base64sha256
  timeout          = 60
  memory_size      = 512
}

resource "aws_lambda_permission" "s3" {
  statement_id  = "AllowS3Invoke"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.validator.function_name
  principal     = "s3.amazonaws.com"
  source_arn    = aws_s3_bucket.lake.arn
}

resource "aws_s3_bucket_notification" "raw" {
  bucket = aws_s3_bucket.lake.id
  lambda_function {
    lambda_function_arn = aws_lambda_function.validator.arn
    events              = ["s3:ObjectCreated:*"]
    filter_prefix       = "raw/"
    filter_suffix       = ".jsonl"
  }
  depends_on = [aws_lambda_permission.s3]
}

# ---------- Catalog and query ----------
resource "aws_glue_catalog_database" "p1" {
  name = replace("${var.prefix}_p1", "-", "_")
}

resource "aws_athena_workgroup" "p1" {
  name          = "${var.prefix}-p1"
  force_destroy = true
  configuration {
    enforce_workgroup_configuration = true
    bytes_scanned_cutoff_per_query  = 104857600 # 100 MB guardrail
    result_configuration {
      output_location = "s3://${aws_s3_bucket.lake.bucket}/athena-results/"
    }
  }
}

output "bucket" { value = aws_s3_bucket.lake.bucket }
output "database" { value = aws_glue_catalog_database.p1.name }
output "workgroup" { value = aws_athena_workgroup.p1.name }
output "validator_function" { value = aws_lambda_function.validator.function_name }
