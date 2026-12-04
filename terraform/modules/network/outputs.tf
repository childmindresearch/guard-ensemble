output "subnet_id" {
  value = aws_subnet.batch.id
}

output "security_group_id" {
  value = aws_security_group.batch.id
}
