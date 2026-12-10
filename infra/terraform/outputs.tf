output "instance_id" {
  description = "EC2 instance ID of the inference node"
  value       = aws_instance.inference_node.id
}

output "public_ip" {
  description = "Ephemeral public IP of the inference node (stored locally in .runtime/)"
  value       = aws_instance.inference_node.public_ip
}

output "inference_base_url" {
  description = "OpenAI-compatible /v1 base URL for the OrthoBio agent"
  value       = "http://${aws_instance.inference_node.public_ip}:8080/v1"
}

output "health_url" {
  description = "Healthcheck URL for readiness polling"
  value       = "http://${aws_instance.inference_node.public_ip}:8080/health"
}
