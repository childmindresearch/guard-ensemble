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
  map_public_ip_on_launch = true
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
  subnet_id      = aws_subnet.batch.id
  route_table_id = aws_route_table.batch.id
}

resource "aws_vpc_endpoint" "s3" {
  vpc_id            = aws_vpc.batch.id
  service_name      = "com.amazonaws.us-east-1.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.batch.id]
}

resource "aws_security_group" "batch" {
  name   = "redactor-batch"
  vpc_id = aws_vpc.batch.id
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}
