# HANDOFF.md — Live Session State & Continuity

- **Active Sprint:** Sprint 1 Complete -> Ready for **Sprint 2** (S3 Corpus, DynamoDB Audit Store, Multi-Model Routing & Urgency Calibration)
- **Cloud Status:** `DESTROYED` (Verified **0** leftover EC2 instances, VPCs, EBS volumes, or IAM roles via `scripts/audit-aws-clean.sh`)
- **Last Verified Baseline Model:** `Qwen2.5-1.5B-Instruct` (`Q4_K_M` GGUF) on `m5.large` (`us-east-1`, `ghcr.io/ggml-org/llama.cpp:server`)
- **Repository:** Public GitHub `za136/enterprise-agent-lab` (`main`)

---

## How Any Agent or Engineer Resumes in < 2 Minutes (Fresh 4-Hour Sandbox)
1. Read `AGENTS.md` -> `SPEC.md` -> `HANDOFF.md` -> `docs/INFRA_DECISIONS.md`.
2. Verify local tools and fresh `ps-sandbox` AWS credentials:
   ```bash
   ./.agents/skills/sandbox-preflight/scripts/preflight.sh
   ```
3. Spin up the ephemeral AWS inference stack (~2 min cold boot; injects `/32` CIDR + Bearer token into gitignored `.runtime/`):
   ```bash
   ./.agents/skills/stack-spinup/scripts/spinup.sh
   ```
4. Load `.runtime/endpoint.env` and run unit tests + evaluation:
   ```bash
   uv run pytest -v
   set -a && source .runtime/endpoint.env && set +a
   uv run python evals/run_sprint1_eval.py
   ```
5. Before ending your session (or before the 4-hour sandbox wipe), destroy AWS resources and verify zero leftovers:
   ```bash
   ./.agents/skills/backup-and-teardown/scripts/teardown.sh
   ```

---

## Sprint 1 Completion Checklist
- [x] Pre-flight check of local tools and `ps-sandbox` IAM guardrails
- [x] Install `terraform` (`1.17.3`) in `~/.local/bin` & initialize secret-guarded public repo
- [x] Governance docs (`AGENTS.md`, `SPEC.md`, `docs/INFRA_DECISIONS.md`, `HANDOFF.md`) & `.agents/skills/*`
- [x] Modular Terraform stack (`infra/terraform/*`) validated & fixed AL2023 `curl-minimal` package conflict
- [x] OrthoBio agent (`src/ortho_agent/*`), 3 knowledge cards, 3 synthetic cases & 7 unit tests passing
- [x] Live AWS `m5.large` spin-up (144s ready), SSM verified `Online`, and 3-case eval saved to `evals/sprint1_baseline.json`
- [x] Clean `terraform destroy` (10/10 destroyed), `audit-aws-clean.sh` passed, and synced to GitHub

---

## Latest Evaluation Summary (`evals/sprint1_baseline.json`)
- **Schema Pass Rate:** `3 / 3` (`100%` valid `OrthoBioAssessment` JSON via `llama.cpp` GBNF grammar)
- **Throughput & Latency on `m5.large`:** `33.76–34.29 tok/s` prompt prefill, `7.87 tok/s` avg generation (`7.71–8.08 tok/s`), `91.53s` avg wall latency.
- **Per-Case Summary:**
  - `CASE-ORTHO-001` (`evaluate_ottawa_ankle_rules`): `schema_valid=True`, `urgency=emergent` (matched `emergent`), `keyword_recall=0.67`, `80.53s`, `7.82 tok/s`.
  - `CASE-ORTHO-002` (`calculate_mirels_score` -> `12/12 high risk`): `schema_valid=True`, `urgency=emergent` (expected `urgent`), `keyword_recall=0.67`, `115.19s`, `7.71 tok/s`.
  - `CASE-BIO-003` (`interpret_bone_turnover_panel` -> `CTX/P1NP 8.84`, secondary HPT): `schema_valid=True`, `urgency=emergent` (expected `semi_urgent`), `keyword_recall=1.0`, `78.87s`, `8.08 tok/s`.
- **Next Action for Sprint 2:** Fix urgency over-triaging via deterministic urgency guardrails in `tools.py`/router, add S3 + DynamoDB audit persistence, and benchmark `MedGemma` / `3B–4B` GGUF vs `1.5B` baseline.
