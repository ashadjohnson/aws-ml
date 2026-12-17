# [Advanced] D3-L07-LAB: S3 -> EventBridge -> Step Functions (Lambda validate, SageMaker train, SNS notify).
# Nothing here costs money at rest. An execution with a valid, large file WOULD start a billable training job;
# the lab's AWS step uploads a 10-row file so the workflow stops at validation.
terraform {
  required_version = ">= 1.5"
  required_providers {
    aws     = { source = "hashicorp/aws", version = ">= 5.0" }
    archive = { source = "hashicorp/archive", version = ">= 2.4" }
  }
}

provider "aws" {
  region = var.region
  default_tags { tags = { Project = "mla-academy", ManagedBy = "aws-ml-course", Lab = "D3-L07-LAB" } }
}

variable "region" { type = string }
variable "prefix" { type = string }
variable "training_image" {
  type        = string
  description = "XGBoost training image for your region (see the SageMaker docs 'Docker registry paths')"
  default     = "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1"
}

data "aws_caller_identity" "me" {}

resource "aws_s3_bucket" "data" {
  bucket        = "${var.prefix}-sfn-${data.aws_caller_identity.me.account_id}"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "data" {
  bucket                  = aws_s3_bucket.data.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_notification" "eventbridge" {
  bucket      = aws_s3_bucket.data.id
  eventbridge = true
}

resource "aws_sns_topic" "alerts" {
  name              = "${var.prefix}-retrain-alerts"
  kms_master_key_id = "alias/aws/sns"
}

# ---------- Lambda: validate ----------
data "archive_file" "validate" {
  type        = "zip"
  source_file = "${path.module}/lambda/validate.py"
  output_path = "${path.module}/.build/validate.zip"
}

resource "aws_iam_role" "lambda" {
  name = "${var.prefix}-sfn-validate-lambda"
  assume_role_policy = jsonencode({ Version = "2012-10-17", Statement = [{ Effect = "Allow",
  Principal = { Service = "lambda.amazonaws.com" }, Action = "sts:AssumeRole" }] })
}

resource "aws_iam_role_policy" "lambda" {
  role = aws_iam_role.lambda.id
  policy = jsonencode({ Version = "2012-10-17", Statement = [
    { Effect = "Allow", Action = ["s3:GetObject"], Resource = "${aws_s3_bucket.data.arn}/raw/*" },
  { Effect = "Allow", Action = ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"], Resource = "*" }] })
}

resource "aws_lambda_function" "validate" {
  function_name    = "${var.prefix}-validate-data"
  role             = aws_iam_role.lambda.arn
  runtime          = "python3.12"
  handler          = "validate.handler"
  filename         = data.archive_file.validate.output_path
  source_code_hash = data.archive_file.validate.output_base64sha256
  timeout          = 30
  memory_size      = 256
}

# ---------- SageMaker training role (used only if a valid file is uploaded) ----------
resource "aws_iam_role" "training" {
  name = "${var.prefix}-sfn-training"
  assume_role_policy = jsonencode({ Version = "2012-10-17", Statement = [{ Effect = "Allow",
  Principal = { Service = "sagemaker.amazonaws.com" }, Action = "sts:AssumeRole" }] })
}

resource "aws_iam_role_policy" "training" {
  role = aws_iam_role.training.id
  policy = jsonencode({ Version = "2012-10-17", Statement = [
    { Effect = "Allow", Action = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"],
    Resource = [aws_s3_bucket.data.arn, "${aws_s3_bucket.data.arn}/*"] },
    { Effect = "Allow", Action = ["ecr:GetAuthorizationToken", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer",
  "logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "cloudwatch:PutMetricData"], Resource = "*" }] })
}

# ---------- Step Functions ----------
resource "aws_iam_role" "states" {
  name = "${var.prefix}-sfn-retrain"
  assume_role_policy = jsonencode({ Version = "2012-10-17", Statement = [{ Effect = "Allow",
  Principal = { Service = "states.amazonaws.com" }, Action = "sts:AssumeRole" }] })
}

resource "aws_iam_role_policy" "states" {
  role = aws_iam_role.states.id
  policy = jsonencode({ Version = "2012-10-17", Statement = [
    { Effect = "Allow", Action = "lambda:InvokeFunction", Resource = aws_lambda_function.validate.arn },
    { Effect = "Allow", Action = "sns:Publish", Resource = aws_sns_topic.alerts.arn },
    { Effect = "Allow", Action = ["sagemaker:CreateTrainingJob", "sagemaker:DescribeTrainingJob", "sagemaker:StopTrainingJob",
    "sagemaker:AddTags"], Resource = "arn:aws:sagemaker:${var.region}:${data.aws_caller_identity.me.account_id}:training-job/churn-*" },
    { Effect = "Allow", Action = "iam:PassRole", Resource = aws_iam_role.training.arn,
    Condition = { StringEquals = { "iam:PassedToService" = "sagemaker.amazonaws.com" } } },
    # .sync integrations create a managed EventBridge rule to learn when the job finishes
    { Effect = "Allow", Action = ["events:PutTargets", "events:PutRule", "events:DescribeRule"],
  Resource = "arn:aws:events:${var.region}:${data.aws_caller_identity.me.account_id}:rule/StepFunctionsGetEventsForSageMakerTrainingJobsRule" }] })
}

resource "aws_sfn_state_machine" "retrain" {
  name     = "${var.prefix}-retrain"
  role_arn = aws_iam_role.states.arn
  type     = "STANDARD"
  definition = templatefile("${path.module}/../statemachine/retrain.asl.json", {
    validate_function_arn = aws_lambda_function.validate.arn
    training_image        = var.training_image
    training_role_arn     = aws_iam_role.training.arn
    bucket                = aws_s3_bucket.data.bucket
    topic_arn             = aws_sns_topic.alerts.arn
  })
}

# ---------- EventBridge: new data under raw/ starts the workflow ----------
resource "aws_cloudwatch_event_rule" "new_data" {
  name = "${var.prefix}-new-raw-data"
  event_pattern = jsonencode({
    source        = ["aws.s3"]
    "detail-type" = ["Object Created"]
    detail = { bucket = { name = [aws_s3_bucket.data.bucket] },
    object = { key = [{ prefix = "raw/" }], size = [{ numeric = [">", 0] }] } }
  })
}

resource "aws_iam_role" "events" {
  name = "${var.prefix}-events-to-sfn"
  assume_role_policy = jsonencode({ Version = "2012-10-17", Statement = [{ Effect = "Allow",
  Principal = { Service = "events.amazonaws.com" }, Action = "sts:AssumeRole" }] })
}

resource "aws_iam_role_policy" "events" {
  role = aws_iam_role.events.id
  policy = jsonencode({ Version = "2012-10-17", Statement = [
  { Effect = "Allow", Action = "states:StartExecution", Resource = aws_sfn_state_machine.retrain.arn }] })
}

resource "aws_cloudwatch_event_target" "sfn" {
  rule     = aws_cloudwatch_event_rule.new_data.name
  arn      = aws_sfn_state_machine.retrain.arn
  role_arn = aws_iam_role.events.arn
  # Input transformer: pass only what the workflow needs
  input_transformer {
    input_paths    = { bucket = "$.detail.bucket.name", key = "$.detail.object.key" }
    input_template = "{\"bucket\": <bucket>, \"key\": <key>}"
  }
}

output "bucket" { value = aws_s3_bucket.data.bucket }
output "state_machine_arn" { value = aws_sfn_state_machine.retrain.arn }
output "rule" { value = aws_cloudwatch_event_rule.new_data.name }
output "topic_arn" { value = aws_sns_topic.alerts.arn }
