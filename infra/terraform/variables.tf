variable "aws_profile" {
  description = "AWS CLI profile for the Pluralsight sandbox"
  type        = string
  default     = "ps-sandbox"
}

variable "aws_region" {
  description = "Allowed sandbox region (us-east-1 or us-west-2)"
  type        = string
  default     = "us-east-1"

  validation {
    condition     = contains(["us-east-1", "us-west-2"], var.aws_region)
    error_message = "Sandbox constraint: only us-east-1 or us-west-2 are permitted."
  }
}

variable "instance_type" {
  description = "EC2 instance type (defaults to m5.large for AVX-512 CPU inference)"
  type        = string
  default     = "m5.large"

  # Enforce Pluralsight sandbox compute allowlist at plan time so invalid types fail fast.
  validation {
    condition = contains([
      "t2.nano", "t2.micro", "t2.small", "t2.medium",
      "t3.nano", "t3.micro", "t3.small", "t3.medium",
      "t3a.nano", "t3a.micro", "t3a.small", "t3a.medium",
      "t4g.nano", "t4g.micro", "t4g.small", "t4g.medium",
      "m4.large", "m5.medium", "m5.large"
    ], var.instance_type)
    error_message = "Sandbox constraint: instance_type must be within t2/t3/t3a/t4g (nano-medium) or m4/m5 (medium-large)."
  }
}

variable "root_volume_gb" {
  description = "Encrypted gp3 root EBS volume size in GB (max 100 GB)"
  type        = number
  default     = 30

  validation {
    condition     = var.root_volume_gb >= 16 && var.root_volume_gb <= 100
    error_message = "Sandbox constraint: root_volume_gb must be between 16 and 100 GB."
  }
}

variable "allowed_cidr" {
  description = "Single workstation /32 CIDR permitted to reach port 8080 (injected at runtime)"
  type        = string

  validation {
    condition     = can(regex("^([0-9]{1,3}\\.){3}[0-9]{1,3}/32$", var.allowed_cidr))
    error_message = "Security policy: allowed_cidr must be an explicit single-host /32 CIDR (never 0.0.0.0/0)."
  }
}

variable "api_key" {
  description = "Ephemeral Bearer API key required by llama-server (injected via TF_VAR_api_key)"
  type        = string
  sensitive   = true

  validation {
    condition     = length(var.api_key) >= 16
    error_message = "Security policy: api_key must be at least 16 characters."
  }
}

variable "model_gguf_url" {
  description = "Direct download URL for the quantized GGUF model (swap in Sprint 2/3 via TF_VAR)"
  type        = string
  default     = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
}
