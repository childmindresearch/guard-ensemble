output "job_queue_name" {
  value = aws_batch_job_queue.guard_ensemble.name
}

output "job_queue_arn" {
  value = aws_batch_job_queue.guard_ensemble.arn
}

output "job_definition_name" {
  value = aws_batch_job_definition.guard_ensemble.name
}

output "job_definition_arn" {
  value = aws_batch_job_definition.guard_ensemble.arn
}
