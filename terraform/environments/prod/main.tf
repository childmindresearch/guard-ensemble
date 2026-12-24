variable "image_tag" {
  type = string
}

variable "mirror_data_bucket_name" {
  type    = string
  default = "cmi-mirror-research-data-production-5895463cf3cfa3086595eb0b89"
}

variable "mirror_data_access_secret_name" {
  type    = string
  default = "msm-controller-mirror-data-access"
}

variable "bucket_drop_data_bucket_name" {
  type    = string
  default = "bucket-drop-prod-data"
}

data "aws_caller_identity" "current" {}

data "aws_iam_role" "devbox" {
  name = "redactor-devbox"
}

locals {
  project     = "guard-ensemble"
  environment = "prod"
  name_prefix = "${local.project}-${local.environment}"
  api_name    = "${local.name_prefix}-assessment-api"
}

module "storage" {
  source      = "../../modules/storage"
  name_prefix = local.name_prefix
}

module "auth" {
  source                         = "../../modules/auth"
  name_prefix                    = local.name_prefix
  account_id                     = data.aws_caller_identity.current.account_id
  devbox_role_arn                = data.aws_iam_role.devbox.arn
  devbox_role_name               = data.aws_iam_role.devbox.name
  ecr_repository_arn             = module.repository.repository_arn
  kms_key_arn                    = module.storage.kms_key_arn
  mirror_data_access_secret_name = var.mirror_data_access_secret_name
  model_cache_bucket_arn         = module.storage.model_cache_bucket_arn
  main_table_arn                 = module.storage.main_table_arn
  api_name                       = local.api_name
  bucket_drop_data_bucket_name   = var.bucket_drop_data_bucket_name
}

module "api" {
  source          = "../../modules/api"
  api_name        = local.api_name
  role_arn        = module.auth.api_role_arn
  main_table_name = module.storage.main_table_name
}

module "repository" {
  source = "../../modules/repository"
}

module "network_basic" {
  source = "../../modules/network_basic"
}

module "batch" {
  source                        = "../../modules/batch"
  name_prefix                   = local.name_prefix
  image_tag                     = var.image_tag
  ecr_image                     = "${module.repository.repository_url}:${var.image_tag}"
  subnet_ids                    = module.network_basic.subnet_ids
  security_group_ids            = [module.network_basic.security_group_id]
  job_role_arn                  = module.auth.pipeline_role_arn
  model_cache_bucket_name       = module.storage.model_cache_bucket_name
  main_table_name               = module.storage.main_table_name
  mirror_data_bucket_name       = var.mirror_data_bucket_name
  mirror_data_access_secret_arn = module.auth.mirror_data_access_secret_arn
  bucket_drop_data_bucket_name  = var.bucket_drop_data_bucket_name
  bucket_drop_data_key_prefix   = "raw/studies/study-msm-1a-2/"
}

module "scheduler" {
  source                   = "../../modules/scheduler"
  name_prefix              = local.name_prefix
  batch_job_queue_arn      = module.batch.job_queue_arn
  batch_job_definition_arn = module.batch.job_definition_arn
}

module "alerts" {
  source                     = "../../modules/alerts"
  name_prefix                = local.name_prefix
  job_queue_arn              = module.batch.job_queue_arn
  schedule_group_name        = module.scheduler.schedule_group_name
  alert_email                = "amani.del_pilar@childmind.org"
  slack_username             = "${local.name_prefix}-alerts"
  slack_lambda_function_name = "${local.name_prefix}-notify-slack"
  slack_webhook_secret_id    = "msm-monitoring-slack-webhook"
}
