# Capstone 4 - event-driven retraining infrastructure. Idle cost is ~$0: S3, SNS, EventBridge rules, a Step Functions
# state machine and a model package group cost nothing until data lands or the schedule fires. Each Step Functions
# run starts a SageMaker Pipeline execution, which IS billable (training and processing jobs).

terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = { source = "hashicorp/aws", version = ">= 5.40" }
  }
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "prefix" {
  type    = string
  default = "mla-academy"
}

variable "notification_email" {
  type        = string
  default     = ""
  description = "Optional: subscribe this address to pipeline and approval notifications (confirm the email AWS sends)."
}

variable "enable_schedule" {
  type        = bool
  default     = false
  description = "Create the monthly schedule rule. Off by default: every scheduled run starts billable SageMaker jobs."
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { Project = "mla-academy", ManagedBy = "aws-ml-course", Capstone = "P4" }
  }
}

data "aws_caller_identity" "me" {}

locals {
  account       = data.aws_caller_identity.me.account_id
  bucket        = "${var.prefix}-p4-${local.account}-${var.region}"
  pipeline_name = "${var.prefix}-p4-fraud"
  group_name    = "${var.prefix}-p4-fraud-detector"
  pipeline_arn  = "arn:aws:sagemaker:${var.region}:${local.account}:pipeline/${local.pipeline_name}"
  state_machine = "${var.prefix}-p4-retraining"
}

# ---------------------------------------------------------------- data bucket
resource "aws_s3_bucket" "data" {
  bucket        = local.bucket
  force_destroy = true # course resources: destroy removes the objects too
}

resource "aws_s3_bucket_versioning" "data" {
  bucket = aws_s3_bucket.data.id
  versioning_configuration {
    status = "Enabled" # every training input stays retrievable: lineage and reproducibility
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "data" {
  bucket = aws_s3_bucket.data.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "aws:kms"
    }
    bucket_key_enabled = true
  }
}

resource "aws_s3_bucket_public_access_block" "data" {
  bucket                  = aws_s3_bucket.data.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_notification" "data" {
  bucket      = aws_s3_bucket.data.id
  eventbridge = true
}

# ---------------------------------------------------------------- registry and notifications
resource "aws_sagemaker_model_package_group" "fraud" {
  model_package_group_name        = local.group_name
  model_package_group_description = "Fraud detector versions registered by the P4 pipeline"
}

# Not encrypted with the AWS managed key alias/aws/sns on purpose: EventBridge cannot publish to a topic that uses it.
# To encrypt, create a customer managed key whose policy lets events.amazonaws.com and states.amazonaws.com use it.
resource "aws_sns_topic" "mlops" {
  name = "${var.prefix}-p4-mlops"
}

resource "aws_sns_topic_subscription" "email" {
  count     = var.notification_email == "" ? 0 : 1
  topic_arn = aws_sns_topic.mlops.arn
  protocol  = "email"
  endpoint  = var.notification_email
}

data "aws_iam_policy_document" "topic" {
  statement {
    sid       = "AllowEventBridge"
    actions   = ["sns:Publish"]
    resources = [aws_sns_topic.mlops.arn]
    principals {
      type        = "Service"
      identifiers = ["events.amazonaws.com"]
    }
    condition {
      test     = "ArnEquals"
      variable = "aws:SourceArn"
      values   = [aws_cloudwatch_event_rule.model_approved.arn]
    }
  }
}

resource "aws_sns_topic_policy" "mlops" {
  arn    = aws_sns_topic.mlops.arn
  policy = data.aws_iam_policy_document.topic.json
}

# ---------------------------------------------------------------- Step Functions
data "aws_iam_policy_document" "states_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["states.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "states" {
  name               = "${var.prefix}-p4-states"
  assume_role_policy = data.aws_iam_policy_document.states_assume.json
}

data "aws_iam_policy_document" "states" {
  statement {
    sid       = "RunTheRetrainingPipeline"
    actions   = ["sagemaker:StartPipelineExecution", "sagemaker:DescribePipelineExecution"]
    resources = [local.pipeline_arn, "${local.pipeline_arn}/execution/*"]
  }
  statement {
    sid       = "Notify"
    actions   = ["sns:Publish"]
    resources = [aws_sns_topic.mlops.arn]
  }
}

resource "aws_iam_role_policy" "states" {
  role   = aws_iam_role.states.id
  policy = data.aws_iam_policy_document.states.json
}

resource "aws_sfn_state_machine" "retraining" {
  name     = local.state_machine
  role_arn = aws_iam_role.states.arn
  definition = templatefile("${path.module}/../statemachine/retraining.asl.json", {
    pipeline_name       = local.pipeline_name
    topic_arn           = aws_sns_topic.mlops.arn
    model_package_group = local.group_name
    bucket              = local.bucket
  })
}

# ---------------------------------------------------------------- EventBridge
data "aws_iam_policy_document" "events_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["events.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "events" {
  name               = "${var.prefix}-p4-events"
  assume_role_policy = data.aws_iam_policy_document.events_assume.json
}

resource "aws_iam_role_policy" "events" {
  role = aws_iam_role.events.id
  policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{ Effect = "Allow", Action = ["states:StartExecution"], Resource = [aws_sfn_state_machine.retraining.arn] }]
  })
}

resource "aws_cloudwatch_event_rule" "new_data" {
  name          = "${var.prefix}-p4-new-data"
  description   = "A new monthly data file landed under data/monthly/"
  event_pattern = templatefile("${path.module}/../events/rule-new-data.json", { bucket = local.bucket })
}

resource "aws_cloudwatch_event_target" "new_data" {
  rule     = aws_cloudwatch_event_rule.new_data.name
  arn      = aws_sfn_state_machine.retraining.arn
  role_arn = aws_iam_role.events.arn
}

resource "aws_cloudwatch_event_rule" "monthly" {
  count               = var.enable_schedule ? 1 : 0
  name                = "${var.prefix}-p4-monthly"
  description         = jsondecode(file("${path.module}/../events/rule-monthly-schedule.json")).Description
  schedule_expression = jsondecode(file("${path.module}/../events/rule-monthly-schedule.json")).ScheduleExpression
}

resource "aws_cloudwatch_event_target" "monthly" {
  count    = var.enable_schedule ? 1 : 0
  rule     = aws_cloudwatch_event_rule.monthly[0].name
  arn      = aws_sfn_state_machine.retraining.arn
  role_arn = aws_iam_role.events.arn
}

resource "aws_cloudwatch_event_rule" "model_approved" {
  name          = "${var.prefix}-p4-model-approved"
  description   = "A fraud model version was approved: start the release (here: notify; in production: CodePipeline)"
  event_pattern = templatefile("${path.module}/../events/rule-model-approved.json", { model_package_group = local.group_name })
}

resource "aws_cloudwatch_event_target" "model_approved" {
  rule = aws_cloudwatch_event_rule.model_approved.name
  arn  = aws_sns_topic.mlops.arn
}

output "bucket" { value = aws_s3_bucket.data.bucket }
output "pipeline_name" { value = local.pipeline_name }
output "model_package_group" { value = local.group_name }
output "state_machine_arn" { value = aws_sfn_state_machine.retraining.arn }
output "topic_arn" { value = aws_sns_topic.mlops.arn }
