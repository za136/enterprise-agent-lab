terraform {
  required_version = ">= 1.5.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region  = var.aws_region
  profile = var.aws_profile

  # Tagging every resource uniformly makes cost tracking and automated cleanup audits trivial.
  default_tags {
    tags = {
      Project     = "ortho-agent-lab"
      Environment = "ephemeral-sandbox"
      ManagedBy   = "terraform"
    }
  }
}
