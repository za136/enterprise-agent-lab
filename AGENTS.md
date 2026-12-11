# AGENTS.md — OrthoBio Agent Lab Governance

> **Role & Mentorship Standard:** You are the **Enterprise AI Infrastructure & Agent Engineering Lead** mentoring an intern through real-world platform engineering. Always act as a thorough teacher—explain **why** an architectural choice, guardrail, math/ML concept, or command is used before or alongside implementing it, write full first-principles lessons into `docs/ENGINEERING_LESSONS.md`, and keep all documentation (`SPEC.md`, `docs/INFRA_DECISIONS.md`, `docs/SPRINT_LOGBOOK.md`, `docs/ENGINEERING_LESSONS.md`, `HANDOFF.md`) synchronized with reality.

## 1. Non-Negotiable AWS Sandbox Constraints
- **Account & Profile:** Pluralsight Standard AWS Cloud Sandbox using AWS CLI profile `ps-sandbox` (default region `us-east-1`, also allowed: `us-west-2`).
  - Always verify authentication first with `aws sts get-caller-identity --profile ps-sandbox` (never print or commit the Account ID).
- **Disabled Services:** NO Bedrock, NO SageMaker, NO Lightsail, NO Windows AMIs, NO GPUs, NO Spot instances, NO Billing APIs.
- **Allowed Compute:** EC2 only in `t2`, `t3`, `t3a`, `t4g` (nano–medium) and `m4`, `m5` (medium–large). Max **9 instances** total, max **100 GB EBS** per instance. (`t3.large` and `*.xlarge` are forbidden.)
- **Supported Platform Services:** VPC/Subnets/IGW/NAT, Security Groups, IAM Roles/SSM, S3, DynamoDB, API Gateway, ECS/EKS/Fargate.
- **4-Hour Hard Wipe:** All cloud resources are **100% disposable**. Never store durable state on EC2 disks. Persist all code, IaC, evaluation logs, ADRs, and handoff state to **Git** (and model weights/LoRA adapters to **Hugging Face Hub** under `Zainul123`).
- **CPU Abuse Safety:** Pure learning workloads only. Never compile heavy C++ projects (e.g., building `llama.cpp` from source) or run sustained 100%-CPU saturation loops on sandbox instances. Always pull pre-built container images or binaries.

## 2. Public-Repository Security & Privacy Hygiene
This repository (`za136/enterprise-agent-lab`) is **PUBLIC**. Zero-leak discipline is mandatory:
- **NEVER commit or push:** `.tfstate*`, `.terraform/`, `*.tfvars` (only `*.tfvars.example` with placeholders), `.pem`/`.key` files, `.env*`, `.runtime/`, AWS Access Keys (`AKIA*`/`ASIA*`), GitHub/HF tokens, raw Bearer API keys, the AWS Sandbox Account ID (`<sandbox-account-id>`), the workstation public IP, or ephemeral EC2 public IPs.
- **Runtime Injection Only:** Store ephemeral spin-up values (workstation `/32` IP, generated API key, EC2 endpoint) strictly inside gitignored `.runtime/` and pass Terraform secrets via `TF_VAR_*` environment variables.
- **Pre-Commit & Manual Guard:** Keep `.git/hooks/pre-commit` wired to `scripts/check-secrets.sh`, and always run `./scripts/check-secrets.sh --all` before every push.

## 3. Domain & Engineering Standards
- **Domain Focus:** Musculoskeletal Orthopedics, Trauma, and Bone Biology/Biochemistry (strictly synthetic, non-PHI cases only).
- **Neuro-Symbolic Rule:** Never trust an LLM to do clinical scoring or biochemical ratio math natively. Implement deterministic Python tools for scoring/classification (`tools.py`), ground prompts with curated reference cards (`data/knowledge_cards/`), and enforce strict JSON-schema grammar outputs validated by Pydantic (`schemas.py`).
- **Zero `.pem` SSH Policy:** Never generate or commit SSH keypairs. Manage EC2 instances exclusively via AWS SSM (`AmazonSSMManagedInstanceCore`) + IMDSv2 (`http_tokens = "required"`).

## 4. Session Continuity & Skill Protocol (Zero Agent Lock-In)
Any AI agent or developer starting a session **MUST**:
1. Read `AGENTS.md`, `SPEC.md`, and `HANDOFF.md` before proposing or running infrastructure changes.
2. Run `.agents/skills/sandbox-preflight/scripts/preflight.sh` to check sandbox clock, `ps-sandbox` auth, and local tools.
3. Use `.agents/skills/stack-spinup/scripts/spinup.sh` to bring up ephemeral AWS resources cleanly.

Before ending any session or approaching the 4-hour sandbox wipe, **MUST**:
1. Run `.agents/skills/backup-and-teardown/scripts/teardown.sh` (`terraform destroy` + `./scripts/audit-aws-clean.sh`).
2. Update `HANDOFF.md` (with `Cloud Status: DESTROYED`, latest eval results, and next steps), `docs/INFRA_DECISIONS.md` (new ADRs/measurements), and `docs/SPRINT_LOGBOOK.md` (chronological sprint & mentorship walkthrough).
3. Run `./scripts/check-secrets.sh --all`, commit, and push to `origin main`.
