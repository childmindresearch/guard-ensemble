variable "name_prefix" {
  type = string
}

variable "alert_email" {
  type = string
}

variable "slack_username" {
  type = string
}

variable "slack_lambda_function_name" {
  type = string
}

variable "slack_webhook_secret_id" {
  type = string
}

variable "job_queue_arn" {
  type = string
}

variable "schedule_group_name" {
  type = string
}
