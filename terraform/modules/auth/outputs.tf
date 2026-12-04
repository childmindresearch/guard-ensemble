output "pipeline_role_arn" {
  value = aws_iam_role.pipeline.arn
}

output "dashboard_role_arn" {
  value = aws_iam_role.dashboard.arn
}

output "api_role_arn" {
  value = aws_iam_role.assessment_api.arn
}

output "mirror_data_access_secret_arn" {
  value = data.aws_secretsmanager_secret.mirror_data_access.arn
}
