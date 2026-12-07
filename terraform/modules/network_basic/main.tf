resource "aws_vpc" "batch" {
  cidr_block           = "10.98.0.0/24"
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags                 = { Name = "guard-ensemble-batch" }
}

# One public subnet per zone so Batch can fall over when a zone has no GPU
# capacity. The /24 VPC splits into exactly four /26 subnets.
locals {
  availability_zones = ["us-east-1a", "us-east-1b", "us-east-1c", "us-east-1d"]
}

resource "aws_subnet" "batch" {
  for_each = { for i, az in local.availability_zones : az => i }

  vpc_id                  = aws_vpc.batch.id
  cidr_block              = cidrsubnet(aws_vpc.batch.cidr_block, 2, each.value)
  availability_zone       = each.key
  map_public_ip_on_launch = true
}

moved {
  from = aws_subnet.batch
  to   = aws_subnet.batch["us-east-1a"]
}

resource "aws_internet_gateway" "batch" {
  vpc_id = aws_vpc.batch.id
}

resource "aws_route_table" "batch" {
  vpc_id = aws_vpc.batch.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.batch.id
  }
}

resource "aws_route_table_association" "batch" {
  for_each = aws_subnet.batch

  subnet_id      = each.value.id
  route_table_id = aws_route_table.batch.id
}

moved {
  from = aws_route_table_association.batch
  to   = aws_route_table_association.batch["us-east-1a"]
}

resource "aws_vpc_endpoint" "s3" {
  vpc_id            = aws_vpc.batch.id
  service_name      = "com.amazonaws.us-east-1.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.batch.id]
}

resource "aws_security_group" "batch" {
  name   = "guard-ensemble-batch"
  vpc_id = aws_vpc.batch.id
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}
