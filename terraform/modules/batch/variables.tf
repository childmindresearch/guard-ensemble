variable "name_prefix" {
  type = string
}

variable "subnet_ids" {
  type = list(string)
}

variable "security_group_ids" {
  type = list(string)
}

variable "image_tag" {
  type = string
}

variable "ecr_image" {
  type = string
}

variable "job_role_arn" {
  type = string
}

variable "model_cache_bucket_name" {
  type = string
}

variable "main_table_name" {
  type = string
}

variable "mirror_data_bucket_name" {
  type = string
}

variable "mirror_data_access_secret_arn" {
  type = string
}

variable "mirror_research_id" {
  type    = string
  default = "5"
}

variable "bucket_drop_data_bucket_name" {
  type = string
}

variable "bucket_drop_data_key_prefix" {
  type    = string
  default = ""
}
