# Enterprise OrthoBio Agent Lab

An ephemeral, Infrastructure-as-Code AWS AI platform and neuro-symbolic **Musculoskeletal Orthopedics & Bone Biology/Biochemistry Agent** designed for reproducible cloud engineering within disposable 4-hour sandboxes.

## Architecture Highlights
- **Disposable Cloud Infra (`infra/terraform/`):** Terraform provisions a dedicated VPC, public subnet, `/32`-restricted Security Group, IAM SSM Instance Profile (IMDSv2 enforced, zero `.pem` SSH keys), private AES256-encrypted **S3 knowledge corpus bucket**, serverless **DynamoDB redacted inference audit table**, and an asymmetric AVX-512 `m5.large` CPU serving pool (`1x Qwen2.5-1.5B-Instruct` fast tier + `3x MedGemma-1.5-4B-IT` biomedical replicas) running pre-built `ghcr.io/ggml-org/llama.cpp:server`.
- **Neuro-Symbolic Clinical Agent (`src/ortho_agent/`):** Combines deterministic Python calculators (`calculate_mirels_score`, `evaluate_ottawa_ankle_rules`, `interpret_bone_turnover_panel`), deterministic red-flag/urgency guardrails & complexity-aware multi-model routing (`router.py`), S3 RAG knowledge-card grounding (`grounding.py`), SHA-256 prompt-redacted DynamoDB auditing (`audit.py`), and bounded GBNF JSON outputs (`OrthoBioAssessment`).
- **Session Continuity & Public-Repo Safety:** Governed by [`AGENTS.md`](AGENTS.md), [`SPEC.md`](SPEC.md), [`docs/INFRA_DECISIONS.md`](docs/INFRA_DECISIONS.md), [`docs/SPRINT_LOGBOOK.md`](docs/SPRINT_LOGBOOK.md), [`HANDOFF.md`](HANDOFF.md), `.agents/skills/*`, and `scripts/check-secrets.sh`.

> **Disclaimer:** All clinical vignettes, tools, and outputs in this repository use **synthetic, non-PHI data** strictly for platform engineering and biomedical AI research/education.

## Quickstart
```bash
# 1. Verify AWS sandbox & local tools
./.agents/skills/sandbox-preflight/scripts/preflight.sh

# 2. Provision ephemeral AWS inference + S3/DynamoDB stack & wait for /health
./.agents/skills/stack-spinup/scripts/spinup.sh

# 3. Run unit tests & live Sprint 2 routed + A/B evaluation
uv run pytest -v
set -a && source .runtime/endpoint.env && set +a
uv run python -u evals/run_sprint2_eval.py

# 4. Destroy all cloud resources & verify clean account
./.agents/skills/backup-and-teardown/scripts/teardown.sh
```
