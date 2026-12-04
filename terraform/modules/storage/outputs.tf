output "main_table_arn" {
  value = aws_dynamodb_table.main.arn
}

output "model_cache_bucket_arn" {
  value = aws_s3_bucket.model_cache.arn
}
