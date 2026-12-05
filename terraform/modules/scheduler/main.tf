data "aws_iam_policy_document" "scheduler_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["scheduler.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "scheduler" {
  name               = "${var.name_prefix}-scheduler"
  assume_role_policy = data.aws_iam_policy_document.scheduler_assume.json
}

resource "aws_iam_role_policy" "scheduler_submit" {
  name = "submit-pipeline-job"
  role = aws_iam_role.scheduler.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = "batch:SubmitJob"
      Resource = [
        var.batch_job_queue_arn,
        var.batch_job_definition_arn,
      ]
    }]
  })
}

resource "aws_scheduler_schedule_group" "batch" {
  name = "${var.name_prefix}-batch"
}

resource "aws_scheduler_schedule" "pipeline" {
  name                         = "${var.name_prefix}-pipeline"
  group_name                   = aws_scheduler_schedule_group.batch.name
  schedule_expression          = "cron(0 0/6 * * ? *)"
  schedule_expression_timezone = "America/New_York"

  state = "ENABLED"
  # state = "DISABLED"

  flexible_time_window {
    mode = "OFF"
  }

  target {
    arn      = "arn:aws:scheduler:::aws-sdk:batch:submitJob"
    role_arn = aws_iam_role.scheduler.arn

    input = jsonencode({
      JobName       = "${var.name_prefix}-pipeline"
      JobQueue      = var.batch_job_queue_arn
      JobDefinition = var.batch_job_definition_arn
    })

    retry_policy {
      maximum_retry_attempts       = 2
      maximum_event_age_in_seconds = 900
    }
  }
}
