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
  source                 = "../../modules/auth"
  name_prefix            = local.name_prefix
  account_id             = data.aws_caller_identity.current.account_id
  devbox_role_arn        = data.aws_iam_role.devbox.arn
  model_cache_bucket_arn = module.storage.model_cache_bucket_arn
  main_table_arn         = module.storage.main_table_arn
  api_name               = local.api_name
}

module "api" {
  source   = "../../modules/api"
  api_name = local.api_name
  role_arn = module.auth.api_role_arn
}

module "repository" {
  source = "../../modules/repository"
}

module "network_basic" {
  source = "../../modules/network_basic"
}
