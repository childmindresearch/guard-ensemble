locals {
  zip_path = "${path.module}/../../../api/build/lambda.zip"
}

resource "aws_cloudwatch_log_group" "assessment_api" {
  name              = "/aws/lambda/${var.api_name}"
  retention_in_days = 30
}

resource "aws_lambda_function" "assessment_api" {
  function_name    = var.api_name
  role             = var.role_arn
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

resource "aws_lambda_function_url" "assessment_api" {
  function_name      = aws_lambda_function.assessment_api.function_name
  authorization_type = "AWS_IAM"
}
