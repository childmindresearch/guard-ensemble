variable "account_id" {
  type = string
}

variable "name_prefix" {
  type = string
}

variable "kms_key_arn" {
  type = string
}

variable "main_table_arn" {
  type = string
}

variable "model_cache_bucket_arn" {
  type = string
}

variable "mirror_data_access_secret_name" {
  type = string
}

variable "bucket_drop_data_bucket_name" {
  type = string
}

variable "api_name" {
  type = string
}

variable "devbox_role_arn" {
  type = string
}

variable "devbox_role_name" {
  type = string
}

variable "ecr_repository_arn" {
  type = string
}
