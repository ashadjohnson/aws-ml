# Capstone 5 - security and operations baseline for the fraud platform: a customer managed KMS key, a multi-region
# CloudTrail trail with S3 data events on the model bucket, CloudTrail -> CloudWatch Logs metric filters with alarms,
# and CloudWatch alarms on the P3 endpoint. Costs while it exists: KMS key ~$1/month, alarms ~$0.10 each per month,
# CloudTrail data events and log ingestion a few cents at course volumes. If you already have a trail, this second
# trail's management events are billed (~$2 per 100,000 events). Destroy it when you are done.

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

variable "endpoint_name" {
  type        = string
  default     = "mla-academy-p3-fraud"
  description = "Endpoint to alarm on (Capstone 3 with --keep). Alarms stay INSUFFICIENT_DATA if it does not exist."
}

variable "alert_email" {
  type    = string
  default = ""
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { Project = "mla-academy", ManagedBy = "aws-ml-course", Capstone = "P5" }
  }
}

data "aws_caller_identity" "me" {}
data "aws_partition" "p" {}

locals {
  account      = data.aws_caller_identity.me.account_id
  trail_name   = "${var.prefix}-p5-trail"
  trail_bucket = "${var.prefix}-p5-trail-${local.account}-${var.region}"
  model_bucket = "${var.prefix}-p5-models-${local.account}-${var.region}"
  trail_arn    = "arn:${data.aws_partition.p.partition}:cloudtrail:${var.region}:${local.account}:trail/${local.trail_name}"
  log_group    = "/mla-academy/p5/cloudtrail"
}

# ---------------------------------------------------------------- KMS
data "aws_iam_policy_document" "key" {
  statement {
    sid       = "AccountAdministration"
    actions   = ["kms:*"]
    resources = ["*"]
    principals {
      type        = "AWS"
      identifiers = ["arn:${data.aws_partition.p.partition}:iam::${local.account}:root"]
    }
  }
  statement {
    sid       = "CloudTrailEncryptLogs"
    actions   = ["kms:GenerateDataKey*", "kms:DescribeKey"]
    resources = ["*"]
    principals {
      type        = "Service"
      identifiers = ["cloudtrail.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceArn"
      values   = [local.trail_arn]
    }
  }
  statement {
    sid       = "CloudWatchLogsEncrypt"
    actions   = ["kms:Encrypt", "kms:Decrypt", "kms:ReEncrypt*", "kms:GenerateDataKey*", "kms:DescribeKey"]
    resources = ["*"]
    principals {
      type        = "Service"
      identifiers = ["logs.${var.region}.amazonaws.com"]
    }
    condition {
      test     = "ArnLike"
      variable = "kms:EncryptionContext:aws:logs:arn"
      values   = ["arn:${data.aws_partition.p.partition}:logs:${var.region}:${local.account}:log-group:${local.log_group}"]
    }
  }
  statement {
    sid       = "CloudWatchAlarmsPublishToEncryptedTopic"
    actions   = ["kms:Decrypt", "kms:GenerateDataKey*"]
    resources = ["*"]
    principals {
      type        = "Service"
      identifiers = ["cloudwatch.amazonaws.com"]
    }
  }
}

resource "aws_kms_key" "platform" {
  description             = "Fraud platform: trail, logs, alerts and model artefacts"
  enable_key_rotation     = true
  deletion_window_in_days = 7
  policy                  = data.aws_iam_policy_document.key.json
}

resource "aws_kms_alias" "platform" {
  name          = "alias/${var.prefix}-p5"
  target_key_id = aws_kms_key.platform.key_id
}

# ---------------------------------------------------------------- buckets (trail logs, model artefacts)
resource "aws_s3_bucket" "trail" {
  bucket        = local.trail_bucket
  force_destroy = true
}

resource "aws_s3_bucket" "models" {
  bucket        = local.model_bucket
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "all" {
  for_each                = { trail = aws_s3_bucket.trail.id, models = aws_s3_bucket.models.id }
  bucket                  = each.value
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "all" {
  for_each = { trail = aws_s3_bucket.trail.id, models = aws_s3_bucket.models.id }
  bucket   = each.value
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm     = "aws:kms"
      kms_master_key_id = aws_kms_key.platform.arn
    }
    bucket_key_enabled = true
  }
}

resource "aws_s3_bucket_versioning" "models" {
  bucket = aws_s3_bucket.models.id
  versioning_configuration {
    status = "Enabled"
  }
}

data "aws_iam_policy_document" "trail_bucket" {
  statement {
    sid       = "CloudTrailAclCheck"
    actions   = ["s3:GetBucketAcl"]
    resources = [aws_s3_bucket.trail.arn]
    principals {
      type        = "Service"
      identifiers = ["cloudtrail.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceArn"
      values   = [local.trail_arn]
    }
  }
  statement {
    sid       = "CloudTrailWrite"
    actions   = ["s3:PutObject"]
    resources = ["${aws_s3_bucket.trail.arn}/AWSLogs/${local.account}/*"]
    principals {
      type        = "Service"
      identifiers = ["cloudtrail.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceArn"
      values   = [local.trail_arn]
    }
    condition {
      test     = "StringEquals"
      variable = "s3:x-amz-acl"
      values   = ["bucket-owner-full-control"]
    }
  }
  statement {
    sid       = "DenyInsecureTransport"
    effect    = "Deny"
    actions   = ["s3:GetObject", "s3:PutObject", "s3:ListBucket", "s3:DeleteObject"]
    resources = [aws_s3_bucket.trail.arn, "${aws_s3_bucket.trail.arn}/*"]
    principals {
      type        = "*"
      identifiers = ["*"]
    }
    condition {
      test     = "Bool"
      variable = "aws:SecureTransport"
      values   = ["false"]
    }
  }
}

resource "aws_s3_bucket_policy" "trail" {
  bucket = aws_s3_bucket.trail.id
  policy = data.aws_iam_policy_document.trail_bucket.json
}

data "aws_iam_policy_document" "models_bucket" {
  statement {
    sid       = "DenyInsecureTransport"
    effect    = "Deny"
    actions   = ["s3:GetObject", "s3:PutObject", "s3:ListBucket", "s3:DeleteObject"]
    resources = [aws_s3_bucket.models.arn, "${aws_s3_bucket.models.arn}/*"]
    principals {
      type        = "*"
      identifiers = ["*"]
    }
    condition {
      test     = "Bool"
      variable = "aws:SecureTransport"
      values   = ["false"]
    }
  }
}

resource "aws_s3_bucket_policy" "models" {
  bucket = aws_s3_bucket.models.id
  policy = data.aws_iam_policy_document.models_bucket.json
}

# ---------------------------------------------------------------- CloudTrail -> CloudWatch Logs
resource "aws_cloudwatch_log_group" "trail" {
  name              = local.log_group
  retention_in_days = 30
  kms_key_id        = aws_kms_key.platform.arn
}

data "aws_iam_policy_document" "trail_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["cloudtrail.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "trail_logs" {
  name               = "${var.prefix}-p5-trail-logs"
  assume_role_policy = data.aws_iam_policy_document.trail_assume.json
}

resource "aws_iam_role_policy" "trail_logs" {
  role = aws_iam_role.trail_logs.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{ Effect = "Allow", Action = ["logs:CreateLogStream", "logs:PutLogEvents"],
    Resource = ["${aws_cloudwatch_log_group.trail.arn}:*"] }]
  })
}

resource "aws_cloudtrail" "platform" {
  name                          = local.trail_name
  s3_bucket_name                = aws_s3_bucket.trail.id
  is_multi_region_trail         = true
  include_global_service_events = true
  enable_log_file_validation    = true
  kms_key_id                    = aws_kms_key.platform.arn
  cloud_watch_logs_group_arn    = "${aws_cloudwatch_log_group.trail.arn}:*"
  cloud_watch_logs_role_arn     = aws_iam_role.trail_logs.arn

  event_selector {
    read_write_type           = "All"
    include_management_events = true
    data_resource {
      type   = "AWS::S3::Object"
      values = ["${aws_s3_bucket.models.arn}/"]
    }
  }
  depends_on = [aws_s3_bucket_policy.trail]
}

# ---------------------------------------------------------------- alerts
resource "aws_sns_topic" "alerts" {
  name              = "${var.prefix}-p5-alerts"
  kms_master_key_id = aws_kms_key.platform.id
}

resource "aws_sns_topic_subscription" "email" {
  count     = var.alert_email == "" ? 0 : 1
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.alert_email
}

locals {
  filters = {
    EndpointConfigChanged = "{ ($.eventSource = \"sagemaker.amazonaws.com\") && (($.eventName = \"UpdateEndpoint\") || ($.eventName = \"DeleteEndpoint\") || ($.eventName = \"UpdateEndpointWeightsAndCapacities\")) }"
    KeyDeletionScheduled  = "{ ($.eventSource = \"kms.amazonaws.com\") && (($.eventName = \"ScheduleKeyDeletion\") || ($.eventName = \"DisableKey\")) }"
    TrailTampering        = "{ ($.eventSource = \"cloudtrail.amazonaws.com\") && (($.eventName = \"StopLogging\") || ($.eventName = \"DeleteTrail\") || ($.eventName = \"UpdateTrail\")) }"
    BucketPolicyChanged   = "{ ($.eventSource = \"s3.amazonaws.com\") && (($.eventName = \"PutBucketPolicy\") || ($.eventName = \"DeleteBucketPublicAccessBlock\")) }"
    ModelApproved         = "{ ($.eventName = \"UpdateModelPackage\") && ($.requestParameters.modelApprovalStatus = \"Approved\") }"
  }
}

resource "aws_cloudwatch_log_metric_filter" "security" {
  for_each       = local.filters
  name           = "${var.prefix}-p5-${each.key}"
  log_group_name = aws_cloudwatch_log_group.trail.name
  pattern        = each.value
  metric_transformation {
    name      = each.key
    namespace = "MLAcademy/Security"
    value     = "1"
  }
}

resource "aws_cloudwatch_metric_alarm" "security" {
  for_each            = local.filters
  alarm_name          = "${var.prefix}-p5-${each.key}"
  alarm_description   = "CloudTrail: ${each.key}. Check who made the call and whether it went through the change process."
  namespace           = "MLAcademy/Security"
  metric_name         = each.key
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
  depends_on          = [aws_cloudwatch_log_metric_filter.security]
}

resource "aws_cloudwatch_metric_alarm" "latency" {
  alarm_name          = "${var.prefix}-p5-endpoint-latency-p99"
  alarm_description   = "Fraud endpoint p99 model latency above 100 ms for 3 of 5 minutes (ModelLatency is in microseconds)"
  namespace           = "AWS/SageMaker"
  metric_name         = "ModelLatency"
  extended_statistic  = "p99"
  dimensions          = { EndpointName = var.endpoint_name, VariantName = "AllTraffic" }
  period              = 60
  evaluation_periods  = 5
  datapoints_to_alarm = 3
  threshold           = 100000
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
}

resource "aws_cloudwatch_metric_alarm" "errors" {
  alarm_name          = "${var.prefix}-p5-endpoint-5xx"
  alarm_description   = "Fraud endpoint returned 5XX errors"
  namespace           = "AWS/SageMaker"
  metric_name         = "Invocation5XXErrors"
  statistic           = "Sum"
  dimensions          = { EndpointName = var.endpoint_name, VariantName = "AllTraffic" }
  period              = 60
  evaluation_periods  = 5
  datapoints_to_alarm = 2
  threshold           = 5
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
}

output "kms_key_alias" { value = aws_kms_alias.platform.name }
output "trail" { value = aws_cloudtrail.platform.name }
output "model_bucket" { value = aws_s3_bucket.models.bucket }
output "alerts_topic" { value = aws_sns_topic.alerts.arn }
output "log_group" { value = aws_cloudwatch_log_group.trail.name }
