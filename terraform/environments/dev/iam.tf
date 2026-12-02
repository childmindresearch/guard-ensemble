data "aws_caller_identity" "current" {}

data "aws_iam_role" "devbox" {
  name = "redactor-devbox"
}

locals {
  account_root = "arn:aws:iam::${data.aws_caller_identity.current.account_id}:root"

  pipeline_principals  = [local.account_root]
  dashboard_principals = [local.account_root]

  table_arns = [
    aws_dynamodb_table.main.arn,
    "${aws_dynamodb_table.main.arn}/index/*",
  ]
}

data "aws_iam_policy_document" "pipeline_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "AWS"
      identifiers = local.pipeline_principals
    }
  }
}

data "aws_iam_policy_document" "dashboard_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "AWS"
      identifiers = local.dashboard_principals
    }
  }
}

# Pipeline Policy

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
}

resource "aws_iam_role" "pipeline" {
  name               = "${local.name_prefix}-pipeline"
  assume_role_policy = data.aws_iam_policy_document.pipeline_assume.json
}

resource "aws_iam_role_policy" "pipeline" {
  name   = "table-access"
  role   = aws_iam_role.pipeline.id
  policy = data.aws_iam_policy_document.pipeline.json
}

# Dashboard Policy

data "aws_iam_policy_document" "dashboard" {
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
    resources = [aws_kms_key.main_table.arn]
    condition {
      test     = "StringEquals"
      variable = "kms:ViaService"
      values   = ["dynamodb.us-east-1.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "dashboard" {
  name               = "${local.name_prefix}-dashboard"
  assume_role_policy = data.aws_iam_policy_document.dashboard_assume.json
}

resource "aws_iam_role_policy" "dashboard" {
  name   = "table-access"
  role   = aws_iam_role.dashboard.id
  policy = data.aws_iam_policy_document.dashboard.json
}

#
# NOTE: Devbox table access is temporary - remove for production deploys
#

resource "aws_iam_role_policy" "devbox_table_access" {
  name   = "devbox-table-access"
  role   = data.aws_iam_role.devbox.id
  policy = data.aws_iam_policy_document.pipeline.json
}
