data "aws_caller_identity" "current" {}

data "aws_iam_role" "devbox" {
  name = "redactor-devbox"
}

locals {
  account_root = "arn:aws:iam::${data.aws_caller_identity.current.account_id}:root"
  table_arns   = [aws_dynamodb_table.main.arn, "${aws_dynamodb_table.main.arn}/index/*"]
}

data "aws_s3_bucket" "model_cache" {
  bucket = "guard-ensemble-prod-model-cache"
}

# Pipeline Policy --------------------------------------------------------------

data "aws_iam_policy_document" "pipeline_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [data.aws_caller_identity.current.account_id]
    }
  }

  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "AWS"
      identifiers = [data.aws_iam_role.devbox.arn]
    }
  }
}

data "aws_iam_policy_document" "pipeline" {
  statement {
    sid = "TableReadWrite"
    actions = [
      "dynamodb:PutItem",
      "dynamodb:UpdateItem",
      "dynamodb:BatchWriteItem",
      "dynamodb:GetItem",
      "dynamodb:BatchGetItem",
      "dynamodb:Query",
      "dynamodb:ConditionCheckItem",
      "dynamodb:DescribeTable",
    ]
    resources = local.table_arns
  }

  statement {
    sid = "TableKey"
    actions = [
      "kms:Encrypt",
      "kms:Decrypt",
      "kms:ReEncrypt*",
      "kms:GenerateDataKey*",
      "kms:DescribeKey",
    ]
    resources = [aws_kms_key.main_table.arn]
    condition {
      test     = "StringEquals"
      variable = "kms:ViaService"
      values   = ["dynamodb.us-east-1.amazonaws.com"]
    }
  }

  statement {
    sid       = "ModelCache"
    actions   = ["s3:ListBucket", "s3:GetBucketLocation"]
    resources = [data.aws_s3_bucket.model_cache.arn]
  }

  statement {
    sid       = "ModelCacheObjects"
    actions   = ["s3:GetObject"]
    resources = ["${data.aws_s3_bucket.model_cache.arn}/*"]
  }
}

resource "aws_iam_role" "pipeline" {
  name               = "${local.name_prefix}-pipeline"
  assume_role_policy = data.aws_iam_policy_document.pipeline_assume.json
}

resource "aws_iam_role_policy" "pipeline" {
  name   = "guard-ensemble-table-access"
  role   = aws_iam_role.pipeline.id
  policy = data.aws_iam_policy_document.pipeline.json
}

# Assessment API ---------------------------------------------------------------

data "aws_iam_policy_document" "lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
    condition {
      test     = "ArnEquals"
      variable = "aws:SourceArn"
      values   = ["arn:aws:lambda:us-east-1:${data.aws_caller_identity.current.account_id}:function:${local.api_name}"]
    }
  }
}

resource "aws_iam_role" "assessment_api" {
  name               = local.api_name
  assume_role_policy = data.aws_iam_policy_document.lambda_assume.json
}

data "aws_iam_policy_document" "read_table" {
  statement {
    sid = "TableRead"
    actions = [
      "dynamodb:GetItem",
      "dynamodb:BatchGetItem",
      "dynamodb:Query",
      "dynamodb:DescribeTable",
      "dynamodb:Scan",
    ]
    resources = local.table_arns
  }

  statement {
    sid = "TableKey"
    actions = [
      "kms:Decrypt",
      "kms:DescribeKey",
    ]
    resources = [aws_kms_key.main_table.arn]
    condition {
      test     = "StringEquals"
      variable = "kms:ViaService"
      values   = ["dynamodb.us-east-1.amazonaws.com"]
    }
  }
}

resource "aws_iam_role_policy" "assessment_api" {
  name   = "guard-ensemble-table-read"
  role   = aws_iam_role.assessment_api.id
  policy = data.aws_iam_policy_document.read_table.json
}

resource "aws_iam_role_policy_attachment" "assessment_api_logs" {
  role       = aws_iam_role.assessment_api.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

# Dashboard --------------------------------------------------------------------

data "aws_iam_policy_document" "dashboard_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "AWS"
      identifiers = [local.account_root]
    }
  }
}

resource "aws_iam_role" "dashboard" {
  name               = "${local.name_prefix}-dashboard"
  assume_role_policy = data.aws_iam_policy_document.dashboard_assume.json
}

data "aws_iam_policy_document" "dashboard_invoke" {
  statement {
    actions   = ["lambda:InvokeFunction", "lambda:InvokeFunctionUrl"]
    resources = [aws_lambda_function.assessment_api.arn]
    condition {
      test     = "StringEquals"
      variable = "lambda:FunctionUrlAuthType"
      values   = ["AWS_IAM"]
    }
  }
}

resource "aws_iam_role_policy" "dashboard_invoke" {
  name   = "invoke-assessment-api"
  role   = aws_iam_role.dashboard.id
  policy = data.aws_iam_policy_document.dashboard_invoke.json
}
