output "kms_key_arn" {
  value = aws_kms_key.main_table.arn
}

output "main_table_arn" {
  value = aws_dynamodb_table.main.arn
}

output "main_table_name" {
  value = aws_dynamodb_table.main.name
}

output "model_cache_bucket_name" {
  value = aws_s3_bucket.model_cache.bucket
}

output "model_cache_bucket_arn" {
  value = aws_s3_bucket.model_cache.arn
}
