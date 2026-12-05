output "table_name" {
  value = module.storage.main_table_name
}

output "table_arn" {
  value = module.storage.main_table_arn
}

output "kms_key_arn" {
  value = module.storage.kms_key_arn
}

output "pipeline_role_arn" {
  value = module.auth.pipeline_role_arn
}

output "dashboard_role_arn" {
  value = module.auth.dashboard_role_arn
}

output "assessment_api_url" {
  value = module.api.function_url
}

output "repository_url" {
  value = module.repository.repository_url
}

output "model_cache_bucket_name" {
  value = module.storage.model_cache_bucket_name
}

output "model_cache_bucket_arn" {
  value = module.storage.model_cache_bucket_arn
}

output "image_tag" {
  value = var.image_tag
}

output "batch_job_queue_name" {
  value = module.batch.job_queue_name
}

output "batch_job_queue_arn" {
  value = module.batch.job_queue_arn
}

output "batch_job_definition_name" {
  value = module.batch.job_definition_name
}

output "batch_job_definition_arn" {
  value = module.batch.job_definition_arn
}
