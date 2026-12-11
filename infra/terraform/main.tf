# Dynamically resolve the latest official Amazon Linux 2023 AMI via SSM Parameter Store
# so our IaC never breaks when AWS rotates AMI IDs.
data "aws_ssm_parameter" "al2023_ami" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
}

data "aws_availability_zones" "available" {
  state = "available"
}

# Dedicated VPC isolates our lab from the AWS default VPC and ensures clean teardown.
resource "aws_vpc" "ortho_vpc" {
  cidr_block           = "10.42.0.0/16"
  enable_dns_support   = true
  enable_dns_hostnames = true

  tags = {
    Name = "ortho-agent-lab-vpc"
  }
}

resource "aws_internet_gateway" "igw" {
  vpc_id = aws_vpc.ortho_vpc.id

  tags = {
    Name = "ortho-agent-lab-igw"
  }
}

# Sprint 1 uses a public subnet + strict /32 Security Group to avoid slow (~5-10 min) NAT Gateway
# provisioning inside a 4-hour sandbox.
resource "aws_subnet" "public" {
  vpc_id                  = aws_vpc.ortho_vpc.id
  cidr_block              = "10.42.1.0/24"
  availability_zone       = data.aws_availability_zones.available.names[0]
  map_public_ip_on_launch = true

  tags = {
    Name = "ortho-agent-lab-public-subnet"
  }
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.ortho_vpc.id

  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.igw.id
  }

  tags = {
    Name = "ortho-agent-lab-public-rt"
  }
}

resource "aws_route_table_association" "public" {
  subnet_id      = aws_subnet.public.id
  route_table_id = aws_route_table.public.id
}

# Zero-SSH Security Group: only port 8080 from the operator's /32 IP is permitted inbound.
resource "aws_security_group" "inference_sg" {
  name        = "ortho-agent-lab-inference-sg"
  description = "Restrict inference endpoint strictly to operator /32 IP; no SSH ingress"
  vpc_id      = aws_vpc.ortho_vpc.id

  ingress {
    description = "llama-server HTTP API from operator workstation /32"
    from_port   = 8080
    to_port     = 8080
    protocol    = "tcp"
    cidr_blocks = [var.allowed_cidr]
  }

  egress {
    description = "Allow outbound pulls (GHCR container, HF GGUF, SSM endpoints)"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "ortho-agent-lab-inference-sg"
  }
}

# IAM Role + Instance Profile for AWS Systems Manager (replaces .pem SSH keys completely).
resource "aws_iam_role" "ec2_ssm_role" {
  name_prefix = "ortho-agent-lab-ec2-"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action = "sts:AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "ec2.amazonaws.com"
        }
      }
    ]
  })
}

resource "aws_iam_role_policy_attachment" "ssm_core" {
  role       = aws_iam_role.ec2_ssm_role.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "ec2_profile" {
  name_prefix = "ortho-agent-lab-profile-"
  role        = aws_iam_role.ec2_ssm_role.name
}

resource "aws_instance" "inference_node" {
  ami                         = data.aws_ssm_parameter.al2023_ami.value
  instance_type               = var.instance_type
  subnet_id                   = aws_subnet.public.id
  vpc_security_group_ids      = [aws_security_group.inference_sg.id]
  iam_instance_profile        = aws_iam_instance_profile.ec2_profile.name
  associate_public_ip_address = true

  # Enforce IMDSv2 to protect instance role credentials from SSRF attacks.
  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 1
  }

  root_block_device {
    volume_type           = "gp3"
    volume_size           = var.root_volume_gb
    encrypted             = true
    delete_on_termination = true
  }

  user_data = templatefile("${path.module}/user_data.sh.tftpl", {
    model_gguf_url = var.model_gguf_url
    api_key        = var.api_key
  })
  user_data_replace_on_change = true

  tags = {
    Name      = "ortho-agent-lab-inference-fast"
    ModelTier = "fast-1.5b"
  }
}

# Sprint 2: Horizontal m5.large replica pool serving MedGemma-1.5-4B-IT (Q4_K_M GGUF) for complex
# RANK/RANKL/OPG & Wnt/Sclerostin bone-biochemistry routing (matches ~2.2x slower 4B CPU service time).
resource "aws_instance" "biomed_node" {
  count                       = var.enable_biomed_node ? var.biomed_replica_count : 0
  ami                         = data.aws_ssm_parameter.al2023_ami.value
  instance_type               = var.instance_type
  subnet_id                   = aws_subnet.public.id
  vpc_security_group_ids      = [aws_security_group.inference_sg.id]
  iam_instance_profile        = aws_iam_instance_profile.ec2_profile.name
  associate_public_ip_address = true

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 1
  }

  root_block_device {
    volume_type           = "gp3"
    volume_size           = var.root_volume_gb
    encrypted             = true
    delete_on_termination = true
  }

  user_data = templatefile("${path.module}/user_data.sh.tftpl", {
    model_gguf_url = var.biomed_model_gguf_url
    api_key        = var.api_key
  })
  user_data_replace_on_change = true

  tags = {
    Name      = "ortho-agent-lab-inference-biomed-${count.index}"
    ModelTier = "biomed-4b"
  }
}

# Sprint 2: Private, encrypted S3 bucket for orthopedic & bone-biochemistry reference corpora.
# bucket_prefix avoids embedding the 12-digit AWS Account ID while force_destroy ensures
# clean single-command teardown at the end of a 4-hour sandbox session.
resource "aws_s3_bucket" "knowledge_corpus" {
  bucket_prefix = "ortho-agent-lab-corpus-"
  force_destroy = true

  tags = {
    Name = "ortho-agent-lab-knowledge-corpus"
  }
}

resource "aws_s3_bucket_public_access_block" "knowledge_corpus" {
  bucket = aws_s3_bucket.knowledge_corpus.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "knowledge_corpus" {
  bucket = aws_s3_bucket.knowledge_corpus.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# Sprint 2: Serverless on-demand DynamoDB table for PHI/prompt-redacted inference audit logs.
resource "aws_dynamodb_table" "inference_audit" {
  name         = "ortho-agent-lab-inference-audit"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "audit_id"

  attribute {
    name = "audit_id"
    type = "S"
  }

  server_side_encryption {
    enabled = true
  }

  tags = {
    Name = "ortho-agent-lab-inference-audit"
  }
}

# Least-privilege IAM policy allowing inference nodes to read corpus objects and write audit records.
resource "aws_iam_role_policy" "ec2_data_plane" {
  name = "ortho-agent-lab-data-plane"
  role = aws_iam_role.ec2_ssm_role.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "ReadKnowledgeCorpus"
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:ListBucket"]
        Resource = [aws_s3_bucket.knowledge_corpus.arn, "${aws_s3_bucket.knowledge_corpus.arn}/*"]
      },
      {
        Sid      = "WriteInferenceAudit"
        Effect   = "Allow"
        Action   = ["dynamodb:PutItem", "dynamodb:GetItem"]
        Resource = [aws_dynamodb_table.inference_audit.arn]
      }
    ]
  })
}
