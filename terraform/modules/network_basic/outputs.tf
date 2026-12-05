output "subnet_ids" {
  value = [for s in aws_subnet.batch : s.id]
}

output "security_group_id" {
  value = aws_security_group.batch.id
}
