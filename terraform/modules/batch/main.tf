# Permissions ------------------------------------------------------------------

# Instance Role

resource "aws_iam_role" "batch_instance" {
  name = "${var.name_prefix}-batch-instance"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "batch_instance_ecs" {
  role       = aws_iam_role.batch_instance.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonEC2ContainerServiceforEC2Role"
}

resource "aws_iam_instance_profile" "batch_instance" {
  name = "${var.name_prefix}-batch-instance"
  role = aws_iam_role.batch_instance.name
}

# Compute Environment ----------------------------------------------------------

resource "aws_launch_template" "batch" {
  name = "${var.name_prefix}-batch"

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 1
  }

  block_device_mappings {
    device_name = "/dev/xvda"

    ebs {
      volume_size           = 128
      volume_type           = "gp3"
      throughput            = 500
      encrypted             = true
      delete_on_termination = true
    }
  }
}

resource "aws_batch_compute_environment" "gpu" {
  name_prefix = "${var.name_prefix}-gpu-"
  type        = "MANAGED"

  compute_resources {
    type                = "EC2"
    allocation_strategy = "BEST_FIT_PROGRESSIVE"
    instance_type       = ["g6e.xlarge"]
    min_vcpus           = 0
    max_vcpus           = 4
    subnets             = var.subnet_ids
    security_group_ids  = var.security_group_ids
    instance_role       = aws_iam_instance_profile.batch_instance.arn

    launch_template {
      launch_template_id = aws_launch_template.batch.id
      version            = aws_launch_template.batch.latest_version
    }
  }

  lifecycle {
    create_before_destroy = true
  }
}

# Job Definition ---------------------------------------------------------------

# Queue

resource "aws_batch_job_queue" "guard_ensemble" {
  name     = "${var.name_prefix}-queue"
  state    = "ENABLED"
  priority = 1
  compute_environment_order {
    order               = 1
    compute_environment = aws_batch_compute_environment.gpu.arn
  }
}

# CloudWatch Log Group

resource "aws_cloudwatch_log_group" "guard_ensemble" {
  name              = "/batch/${var.name_prefix}"
  retention_in_days = 30
}

# Job

resource "aws_batch_job_definition" "guard_ensemble" {
  name                  = var.name_prefix
  type                  = "container"
  platform_capabilities = ["EC2"]

  retry_strategy {
    attempts = 2
    evaluate_on_exit {
      on_status_reason = "Host EC2*"
      action           = "RETRY"
    }
    evaluate_on_exit {
      on_exit_code = "*"
      action       = "EXIT"
    }
  }

  timeout {
    attempt_duration_seconds = 2 * 60 * 60
  }

  container_properties = jsonencode({
    image      = var.ecr_image
    jobRoleArn = var.job_role_arn
    environment = [
      # Suppress diff noise by constructing the env list from map kv iteration,
      # otherwise the array order deviates from state, causing plan/apply to
      # show unnecessary changes
      for name, value in {
        AWS_REGION                    = "us-east-1"
        AWS_DEFAULT_REGION            = "us-east-1"
        GUARD_ENSEMBLE_WORKER_LOG     = "stderr"
        PYTHONUNBUFFERED              = "1"
        MODEL_CACHE_BUCKET            = var.model_cache_bucket_name
        GUARD_ENSEMBLE_LOAD_FORMAT    = "tensorizer"
        GUARD_ENSEMBLE_TABLE          = var.main_table_name
        GUARD_ENSEMBLE_VERSION        = var.image_tag
        MIRROR_DATA_BUCKET            = var.mirror_data_bucket_name
        MIRROR_DATA_ACCESS_SECRET_ARN = var.mirror_data_access_secret_arn
        MIRROR_RESEARCH_ID            = var.mirror_research_id
        BUCKET_DROP_DATA_BUCKET       = var.bucket_drop_data_bucket_name
        BUCKET_DROP_DATA_KEY_PREFIX   = var.bucket_drop_data_key_prefix
      } : { name = name, value = value }
    ]
    resourceRequirements = [
      { type = "VCPU", value = "4" },
      { type = "MEMORY", value = "28000" },
      { type = "GPU", value = "1" },
    ]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.guard_ensemble.name
        "awslogs-region"        = "us-east-1"
        "awslogs-stream-prefix" = "${var.name_prefix}"
      }
    }
  })
}
