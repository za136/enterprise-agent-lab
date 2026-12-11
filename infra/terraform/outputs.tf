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
  description = "Healthcheck URL for fast-tier readiness polling"
  value       = "http://${aws_instance.inference_node.public_ip}:8080/health"
}

output "biomed_instance_id" {
  description = "EC2 instance ID of the biomedical 4B inference node"
  value       = var.enable_biomed_node ? aws_instance.biomed_node[0].id : ""
}

output "biomed_public_ip" {
  description = "Ephemeral public IP of the biomedical 4B inference node (stored locally in .runtime/)"
  value       = var.enable_biomed_node ? aws_instance.biomed_node[0].public_ip : ""
}

output "biomed_inference_base_url" {
  description = "OpenAI-compatible /v1 base URL for the biomedical 4B node"
  value       = var.enable_biomed_node ? "http://${aws_instance.biomed_node[0].public_ip}:8080/v1" : ""
}

output "biomed_health_url" {
  description = "Primary healthcheck URL for biomedical 4B readiness polling"
  value       = var.enable_biomed_node ? "http://${aws_instance.biomed_node[0].public_ip}:8080/health" : ""
}

output "biomed_instance_ids" {
  description = "All EC2 instance IDs in the biomedical 4B replica pool"
  value       = aws_instance.biomed_node[*].id
}

output "biomed_public_ips" {
  description = "Ephemeral public IPs of all biomedical 4B replicas (stored locally in .runtime/)"
  value       = aws_instance.biomed_node[*].public_ip
}

output "biomed_inference_base_urls" {
  description = "OpenAI-compatible /v1 base URLs for all biomedical 4B replicas"
  value       = [for inst in aws_instance.biomed_node : "http://${inst.public_ip}:8080/v1"]
}

output "s3_corpus_bucket" {
  description = "Ephemeral private S3 bucket holding orthopedic & bone-biology grounding cards"
  value       = aws_s3_bucket.knowledge_corpus.bucket
}

output "dynamodb_audit_table" {
  description = "DynamoDB table storing redacted structured inference audit records"
  value       = aws_dynamodb_table.inference_audit.name
}
