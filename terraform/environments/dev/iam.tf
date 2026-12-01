data "aws_caller_identity" "current" {}

locals {
  account_root    = "arn:aws:iam::${data.aws_caller_identity.current.account_id}:root"
  devbox_role_arn = "arn:aws:iam::103625405479:role/terraform-2cdc9f91b0e0d288611c36fd3f"

  pipeline_principals  = [local.account_root, local.devbox_role_arn]
  dashboard_principals = [local.account_root, local.devbox_role_arn]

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
  description        = "guard-ensemble pipeline: writes risk assessments to ${aws_dynamodb_table.main.name}"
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

