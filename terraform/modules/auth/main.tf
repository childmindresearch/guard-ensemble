locals {
  table_arns = [var.main_table_arn, "${var.main_table_arn}/index/*"]
}

data "aws_secretsmanager_secret" "mirror_data_access" {
  name = var.mirror_data_access_secret_name
}

data "aws_s3_bucket" "bucket_drop" {
  bucket = var.bucket_drop_data_bucket_name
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
      values   = [var.account_id]
    }
  }

  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "AWS"
      identifiers = [var.devbox_role_arn]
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
    resources = [var.kms_key_arn]
    condition {
      test     = "StringEquals"
      variable = "kms:ViaService"
      values   = ["dynamodb.us-east-1.amazonaws.com"]
    }
  }

  statement {
    sid       = "ModelCache"
    actions   = ["s3:ListBucket", "s3:GetBucketLocation"]
    resources = [var.model_cache_bucket_arn]
  }

  statement {
    sid       = "ModelCacheObjects"
    actions   = ["s3:GetObject"]
    resources = ["${var.model_cache_bucket_arn}/*"]
  }

  statement {
    sid       = "MirrorDataAccessSecret"
    actions   = ["secretsmanager:GetSecretValue"]
    resources = [data.aws_secretsmanager_secret.mirror_data_access.arn]
  }

  statement {
    sid       = "ChatDropData"
    actions   = ["s3:ListBucket", "s3:GetBucketLocation"]
    resources = [data.aws_s3_bucket.bucket_drop.arn]
  }

  statement {
    sid       = "ChatDropDataObjects"
    actions   = ["s3:GetObject"]
    resources = ["${data.aws_s3_bucket.bucket_drop.arn}/*"]
  }
}

resource "aws_iam_role" "pipeline" {
  name               = "${var.name_prefix}-pipeline"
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
      values   = ["arn:aws:lambda:us-east-1:${var.account_id}:function:${var.api_name}"]
    }
  }
}

resource "aws_iam_role" "assessment_api" {
  name               = var.api_name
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
    ]
    resources = local.table_arns
  }

  statement {
    sid = "TableKey"
    actions = [
      "kms:Decrypt",
      "kms:DescribeKey",
    ]
    resources = [var.kms_key_arn]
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
      identifiers = ["arn:aws:iam::${var.account_id}:root"]
    }
  }
}

resource "aws_iam_role" "dashboard" {
  name               = "${var.name_prefix}-dashboard"
  assume_role_policy = data.aws_iam_policy_document.dashboard_assume.json
}

data "aws_iam_policy_document" "dashboard_invoke" {
  statement {
    actions   = ["lambda:InvokeFunction", "lambda:InvokeFunctionUrl"]
    resources = ["arn:aws:lambda:us-east-1:${var.account_id}:function:${var.api_name}"]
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

# Devbox -----------------------------------------------------------------------
#
# The devbox role is managed outside this project; this grants it just enough
# to publish the pipeline image and stage model weights.

data "aws_iam_policy_document" "devbox_publish" {
  statement {
    sid       = "EcrAuth"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid = "EcrPush"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:InitiateLayerUpload",
      "ecr:UploadLayerPart",
      "ecr:CompleteLayerUpload",
      "ecr:PutImage",
      "ecr:BatchGetImage",
      "ecr:GetDownloadUrlForLayer",
      "ecr:DescribeImages",
    ]
    resources = [var.ecr_repository_arn]
  }

  statement {
    sid       = "ModelCache"
    actions   = ["s3:ListBucket", "s3:GetBucketLocation"]
    resources = [var.model_cache_bucket_arn]
  }

  statement {
    sid = "ModelCacheObjects"
    actions = [
      "s3:GetObject",
      "s3:PutObject",
      "s3:AbortMultipartUpload",
    ]
    resources = ["${var.model_cache_bucket_arn}/*"]
  }
}

resource "aws_iam_role_policy" "devbox_publish" {
  name   = "${var.name_prefix}-publish"
  role   = var.devbox_role_name
  policy = data.aws_iam_policy_document.devbox_publish.json
}
