output "repository_name" {
  value = aws_ecr_repository.guard_ensemble.name
}

output "repository_url" {
  value = aws_ecr_repository.guard_ensemble.repository_url
}

output "repository_arn" {
  value = aws_ecr_repository.guard_ensemble.arn
}
