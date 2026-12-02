locals {
  zip_path = "${path.module}/../../../api/build/lambda.zip"
  api_name = "${local.name_prefix}-assessment-api"
}

# Execution role: Lambda needs its own trust policy (the dashboard role only trusts the account root)
data "aws_iam_policy_document" "lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "assessment_api" {
  name               = local.api_name
  assume_role_policy = data.aws_iam_policy_document.lambda_assume.json
}

# Reuse the read-only table policy already defined in iam.tf
resource "aws_iam_role_policy" "assessment_api_table" {
  name   = "table-read"
  role   = aws_iam_role.assessment_api.id
  policy = data.aws_iam_policy_document.dashboard.json
}

resource "aws_iam_role_policy_attachment" "assessment_api_logs" {
  role       = aws_iam_role.assessment_api.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

resource "aws_cloudwatch_log_group" "assessment_api" {
  name              = "/aws/lambda/${local.api_name}"
  retention_in_days = 30
}

resource "aws_lambda_function" "assessment_api" {
  function_name    = local.api_name
  role             = aws_iam_role.assessment_api.arn
  runtime          = "python3.14"
  architectures    = ["x86_64"]
  handler          = "assessment_api.main.handler"
  filename         = local.zip_path
  source_code_hash = filebase64sha256(local.zip_path)
  timeout          = 15
  memory_size      = 512

  environment {
    variables = {
      GUARD_ENSEMBLE_TABLE = aws_dynamodb_table.main.name
    }
  }

  depends_on = [aws_cloudwatch_log_group.assessment_api]
}

# Auth: SigV4 via IAM. Only principals granted lambda:InvokeFunctionUrl can call it.
resource "aws_lambda_function_url" "assessment_api" {
  function_name      = aws_lambda_function.assessment_api.function_name
  authorization_type = "AWS_IAM"
}

# Let the dashboard role call the URL
data "aws_iam_policy_document" "dashboard_invoke" {
  statement {
    actions   = ["lambda:InvokeFunctionUrl"]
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

