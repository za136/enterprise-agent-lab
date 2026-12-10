# Enterprise OrthoBio Agent Lab

An ephemeral, Infrastructure-as-Code AWS AI platform and neuro-symbolic **Musculoskeletal Orthopedics & Bone Biology/Biochemistry Agent** designed for reproducible cloud engineering within disposable 4-hour sandboxes.

## Architecture Highlights
- **Disposable Cloud Infra (`infra/terraform/`):** Terraform provisions a dedicated VPC, public subnet, `/32`-restricted Security Group, IAM SSM Instance Profile (IMDSv2 enforced, zero `.pem` SSH keys), and an AVX-512 `m5.large` running pre-built `ghcr.io/ggml-org/llama.cpp:server` with `Q4_K_M` GGUF models.
- **Neuro-Symbolic Clinical Agent (`src/ortho_agent/`):** Combines deterministic Python calculators (`calculate_mirels_score`, `evaluate_ottawa_ankle_rules`, `interpret_bone_turnover_panel`), markdown knowledge-card grounding (`data/knowledge_cards/`), and grammar-enforced Pydantic JSON outputs (`OrthoBioAssessment`).
- **Session Continuity & Public-Repo Safety:** Governed by [`AGENTS.md`](AGENTS.md), [`SPEC.md`](SPEC.md), [`docs/INFRA_DECISIONS.md`](docs/INFRA_DECISIONS.md), [`HANDOFF.md`](HANDOFF.md), `.agents/skills/*`, and `scripts/check-secrets.sh`.

> **Disclaimer:** All clinical vignettes, tools, and outputs in this repository use **synthetic, non-PHI data** strictly for platform engineering and biomedical AI research/education.

## Quickstart
```bash
# 1. Verify AWS sandbox & local tools
./.agents/skills/sandbox-preflight/scripts/preflight.sh

# 2. Provision ephemeral AWS inference node & wait for /health
./.agents/skills/stack-spinup/scripts/spinup.sh

# 3. Run unit tests & live evaluation
uv run pytest -v
set -a && source .runtime/endpoint.env && set +a
uv run python evals/run_sprint1_eval.py

# 4. Destroy all cloud resources & verify clean account
./.agents/skills/backup-and-teardown/scripts/teardown.sh
```
