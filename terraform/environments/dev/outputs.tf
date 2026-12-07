output "table_name" {
  value = aws_dynamodb_table.main.name
}

output "table_arn" {
  value = aws_dynamodb_table.main.arn
}

output "kms_key_arn" {
  value = aws_kms_key.main_table.arn
}

output "pipeline_role_arn" {
  value = aws_iam_role.pipeline.arn
}

output "dashboard_role_arn" {
  value = aws_iam_role.dashboard.arn
}

output "assessment_api_arn" {
  value = aws_lambda_function.assessment_api.arn
}

output "assessment_api_url" {
  value = aws_lambda_function_url.assessment_api.function_url
}
