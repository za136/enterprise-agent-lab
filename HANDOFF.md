# HANDOFF.md — Live Session State & Continuity

- **Active Sprint:** Sprint 2 Complete -> Ready for **Sprint 3** (Off-Sandbox QLoRA/LoRA Fine-Tuning -> GGUF -> Hugging Face Hub `Zainul123` -> AWS A/B Benchmark)
- **Cloud Status:** `DESTROYED` (Verified **0** leftover EC2 instances, VPCs, EBS volumes, IAM roles, S3 buckets, or DynamoDB tables via `scripts/audit-aws-clean.sh`)
- **Last Verified Serving Stack:** `1x m5.large` (`Qwen2.5-1.5B-Instruct-Q4_K_M`) + `3x m5.large` (`MedGemma-1.5-4B-IT-Q4_K_M`) + Private AES256 S3 Corpus + `PAY_PER_REQUEST` DynamoDB Redacted Audit Table (`us-east-1`)
- **Repository:** Public GitHub `za136/enterprise-agent-lab` (`main`)

---

## How Any Agent or Engineer Resumes in < 3 Minutes (Fresh 4-Hour Sandbox)
1. Read `AGENTS.md` -> `SPEC.md` -> `HANDOFF.md` -> `docs/INFRA_DECISIONS.md`.
2. Verify local tools and fresh `ps-sandbox` AWS credentials:
   ```bash
   ./.agents/skills/sandbox-preflight/scripts/preflight.sh
   ```
3. Spin up the ephemeral AWS inference + data stack (~2.5 min cold boot; syncs `data/knowledge_cards/` to S3 and writes endpoints into gitignored `.runtime/endpoint.env`):
   ```bash
   ./.agents/skills/stack-spinup/scripts/spinup.sh
   ```
4. Load `.runtime/endpoint.env` and run unit tests + live evaluation:
   ```bash
   uv run pytest -v
   set -a && source .runtime/endpoint.env && set +a
   uv run python -u evals/run_sprint2_eval.py
   ```
5. Before ending your session (or before the 4-hour sandbox wipe), destroy AWS resources and verify zero leftovers across EC2, VPC, EBS, IAM, S3, and DynamoDB:
   ```bash
   ./.agents/skills/backup-and-teardown/scripts/teardown.sh
   ```

---

## Sprint 1 & Sprint 2 Completion Checklist
- [x] **Sprint 1:** Modular Terraform VPC/SG/IAM-SSM/IMDSv2 stack, 3 deterministic calculators, flat GBNF schema, 3-case baseline (`evals/sprint1_baseline.json`), and secret-guarded public GitHub repo
- [x] **Sprint 2 Infra:** Private encrypted S3 knowledge corpus bucket (`force_destroy = true`), `PAY_PER_REQUEST` encrypted DynamoDB audit table, and horizontal `1x` fast + `3x` biomed `m5.large` replica pool (`4 / 9` sandbox EC2 quota)
- [x] **Sprint 2 Neuro-Symbolic Guardrails:** Deterministic urgency calibration + red-flag gate (`src/ortho_agent/router.py`), bounded GBNF array schemas (`maxItems: 4` in `src/ortho_agent/schemas.py`), S3 RAG loader (`src/ortho_agent/grounding.py`), and SHA-256 prompt-redacted DynamoDB audit persistence (`src/ortho_agent/audit.py`)
- [x] **Sprint 2 Verification:** 12/12 `pytest` unit tests passing + live 15-case golden & 3-case head-to-head A/B AWS benchmark saved to `evals/sprint2_results.json`
- [x] **Sprint 2 Teardown:** All 18 Terraform AWS resources destroyed, `audit-aws-clean.sh` passed (`0` leftovers across all 6 AWS resource classes), and pushed cleanly to GitHub

---

## Latest Evaluation Summary (`evals/sprint2_results.json`)
- **15-Case Routed Golden Benchmark (`8` `Qwen2.5-1.5B` trauma/scoring + `7` `MedGemma-1.5-4B` bone-biochemistry/oncology):**
  - **Schema Pass Rate:** `15 / 15` (`100%` valid `OrthoBioAssessment` JSON via bounded GBNF grammar)
  - **Urgency Accuracy:** **`15 / 15` (`100%`)** across `emergent` (3), `urgent` (3), `semi_urgent` (6), and `routine` (3)—up from `33.3%` (`1/3`) in Sprint 1!
  - **S3 Grounding & DynamoDB Redacted Auditing:** `15 / 15` grounded from live S3 corpus; `15 / 15` redacted audit records (`prompt_redacted=true`, SHA-256 prompt hash, zero raw vignette text) verified in DynamoDB.
  - **Wall-Clock Execution:** Completed all 15 routed cases + 3 A/B counterfactuals (18 total CPU LLM evaluations) in **`8m 03s`** across the 4 `m5.large` nodes (`5.78 tok/s` blended generation).
- **3-Case Head-to-Head A/B Model Comparison on `m5.large`:**
  - `Qwen2.5-1.5B-Instruct-Q4_K_M`: **`7.73 tok/s`**, **`35.19s` avg latency** (`2.68x` faster than 4B), `0.667` A/B keyword recall (`0.500` across all 8 routed trauma cases).
  - `MedGemma-1.5-4B-IT-Q4_K_M`: **`3.49 tok/s`**, **`94.16s` avg latency**, **`0.780` A/B keyword recall**—and **`0.953` avg keyword recall** across the 7 routed bone-biology cases (`6 / 7` scored **`1.00`** on RANKL/OPG, Wnt/Sclerostin, glucocorticoid apoptosis, PTH, and disuse osteoporosis!).
- **Clear Motivation & Next Action for Sprint 3:** Notice the speed-vs-domain-terminology gap we just measured! `Qwen2.5-1.5B` runs `2.68x` faster (`33–35s` vs `94–129s`) on CPU, while `MedGemma-1.5-4B` achieves dramatically higher domain terminology recall (`0.953` vs `0.500`). In **Sprint 3**, we will QLoRA/LoRA fine-tune our fast `1.5B` (or `3B`) model off-sandbox (Colab/Kaggle T4 GPU) on synthetic orthopedic trauma & bone-remodeling JSON cases, quantize to `Q4_K_M` GGUF, push to Hugging Face Hub (`Zainul123`), and deploy into this exact Terraform stack via `TF_VAR_model_gguf_url` to get **4B-grade orthopedic terminology precision at 1.5B CPU speed**!
