#
# NOTE: This module is WIP - use the `network_basic` module for initial deploy
#       > Copied from ChatDrop Redactor network module
#       > https://github.com/childmindresearch/bucket-drop/blob/main/terraform/redactor/modules/network/main.tf
#

locals {
  batch_interface_endpoints = toset([
    "ecr.api",
    "ecr.dkr",
    "ecs",
    "ecs-agent",
    "logs",
  ])
}

resource "aws_vpc" "batch" {
  cidr_block           = "10.98.0.0/24"
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags                 = { Name = "redactor-batch" }
}

resource "aws_subnet" "batch" {
  vpc_id                  = aws_vpc.batch.id
  cidr_block              = "10.98.0.0/26"
  availability_zone       = "us-east-1a"
  map_public_ip_on_launch = false
}

resource "aws_route_table" "batch" {
  vpc_id = aws_vpc.batch.id
}

resource "aws_route_table_association" "batch" {
  subnet_id      = aws_subnet.batch.id
  route_table_id = aws_route_table.batch.id
}

resource "aws_vpc_endpoint" "s3" {
  vpc_id            = aws_vpc.batch.id
  service_name      = "com.amazonaws.us-east-1.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.batch.id]

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "GuardEnsembleRead"
        Effect    = "Allow"
        Principal = "*"
        Action    = "s3:*"
        Resource = [
          "${var.model_cache_bucket_arn}",
          "${var.model_cache_bucket_arn}/*",
          "${var.mirror_data_bucket_arn}",
          "${var.mirror_data_bucket_arn}/*",
        ]
      },
      {
        Sid       = "EcrImageLayers"
        Effect    = "Allow"
        Principal = "*"
        Action    = "s3:GetObject"
        Resource  = "arn:aws:s3:::prod-us-east-1-starport-layer-bucket/*"
      },
    ]
  })
}

resource "aws_security_group" "batch" {
  name   = "redactor-batch"
  vpc_id = aws_vpc.batch.id
  egress {
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = [aws_vpc.batch.cidr_block]
  }
  egress {
    from_port       = 443
    to_port         = 443
    protocol        = "tcp"
    prefix_list_ids = [aws_vpc_endpoint.s3.prefix_list_id]
  }
}

resource "aws_security_group" "batch_endpoints" {
  name   = "redactor-batch-endpoints"
  vpc_id = aws_vpc.batch.id
  ingress {
    from_port       = 443
    to_port         = 443
    protocol        = "tcp"
    security_groups = [aws_security_group.batch.id]
  }
}

resource "aws_vpc_endpoint" "batch" {
  for_each = local.batch_interface_endpoints

  vpc_id              = aws_vpc.batch.id
  service_name        = "com.amazonaws.us-east-1.${each.key}"
  vpc_endpoint_type   = "Interface"
  subnet_ids          = [aws_subnet.batch.id]
  security_group_ids  = [aws_security_group.batch_endpoints.id]
  private_dns_enabled = true
  tags                = { Name = "redactor-batch-${each.key}" }
}
