resource "aws_sns_topic" "batch_failures" {
  name = "${var.name_prefix}-batch-failures"
}

resource "aws_sns_topic_subscription" "email" {
  topic_arn = aws_sns_topic.batch_failures.arn
  protocol  = "email"
  endpoint  = "amani.del_pilar@childmind.org"
}

resource "aws_cloudwatch_metric_alarm" "batch_submit_failures" {
  alarm_name          = "${var.name_prefix}-batch-submit-failures"
  alarm_description   = "Scheduler exhausted retries attempting to submit batch job"
  comparison_operator = "GreaterThanThreshold"
  threshold           = 0
  metric_name         = "FailedInvocations"
  namespace           = "AWS/Scheduler"
  dimensions          = { ScheduleGroup = var.schedule_group_name }
  period              = 300
  evaluation_periods  = 1
  statistic           = "Sum"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.batch_failures.arn]
}

resource "aws_cloudwatch_event_rule" "job_failed" {
  name = "guard-ensemble-job-failed"
  event_pattern = jsonencode({
    source        = ["aws.batch"]
    "detail-type" = ["Batch Job State Change"]
    detail = {
      status   = ["FAILED"]
      jobQueue = [var.job_queue_arn]
    }
  })
}

resource "aws_sns_topic_policy" "batch_failures" {
  arn = aws_sns_topic.batch_failures.arn
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "AllowJobFailedRule"
        Effect    = "Allow"
        Principal = { Service = "events.amazonaws.com" }
        Action    = "sns:Publish"
        Resource  = aws_sns_topic.batch_failures.arn
        Condition = {
          ArnEquals = { "aws:SourceArn" = aws_cloudwatch_event_rule.job_failed.arn }
        }
      },
      {
        Sid       = "AllowSubmitFailuresAlarm"
        Effect    = "Allow"
        Principal = { Service = "cloudwatch.amazonaws.com" }
        Action    = "sns:Publish"
        Resource  = aws_sns_topic.batch_failures.arn
        Condition = {
          ArnEquals = { "aws:SourceArn" = aws_cloudwatch_metric_alarm.batch_submit_failures.arn }
        }
      },
    ]
  })
}

resource "aws_cloudwatch_event_target" "notify" {
  rule = aws_cloudwatch_event_rule.job_failed.name
  arn  = aws_sns_topic.batch_failures.arn

  input_transformer {
    input_paths = {
      name   = "$.detail.jobName"
      id     = "$.detail.jobId"
      reason = "$.detail.statusReason"
    }
    input_template = "\"Guard Ensemble job <name> (<id>) FAILED: <reason>\""
  }
}

data "aws_secretsmanager_secret_version" "slack_webhook" {
  secret_id = var.slack_webhook_secret_id
}

module "notify_slack" {
  source  = "terraform-aws-modules/notify-slack/aws"
  version = "~> 7.0"

  sns_topic_name = aws_sns_topic.batch_failures.name

  slack_webhook_url        = data.aws_secretsmanager_secret_version.slack_webhook.secret_string
  slack_channel            = "msm-bot"
  slack_username           = var.slack_username
  lambda_function_name     = var.slack_lambda_function_name
  iam_role_name_prefix     = var.name_prefix
  recreate_missing_package = true
}
