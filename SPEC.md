# SPEC.md — OrthoBio Agent Lab Roadmap

## Vision
Build an enterprise-grade, reproducible, ephemeral AWS AI platform and specialized **Musculoskeletal Orthopedics & Bone Biology/Biochemistry Agent** from scratch. Because our cloud sandbox wipes every ~4 hours and has no GPUs, the platform separates **durable code/IaC/evals (Git)** and **model artifacts (Hugging Face Hub)** from **disposable compute (Terraform on AWS)**.

---

## Multi-Sprint Roadmap

### Sprint 1 (Complete): Ephemeral AWS CPU Inference + OrthoBio Neuro-Symbolic Agent
- **Infra:** Terraform-managed VPC (`10.42.0.0/16`), Public Subnet, IGW, `/32`-restricted Security Group, IAM SSM Instance Profile (IMDSv2 enforced, zero `.pem` SSH keys), and `m5.large` (2 vCPU AVX-512, 8 GB RAM, 30 GB encrypted `gp3`) running pre-built `ghcr.io/ggml-org/llama.cpp:server` with `Qwen2.5-1.5B-Instruct` (`Q4_K_M` GGUF).
- **Agent (`src/ortho_agent/`):**
  - 3 deterministic calculators/classifiers: `calculate_mirels_score`, `evaluate_ottawa_ankle_rules`, `interpret_bone_turnover_panel` (P1NP, CTX, 25-OH Vitamin D, PTH, DEXA T-score).
  - Curated markdown grounding cards (`data/knowledge_cards/`): fracture healing & emergent red flags, RANK/RANKL/OPG & Wnt/Sclerostin bone biochemistry, pathologic fracture & trauma scoring.
  - Grammar-constrained flat JSON output (`OrthoBioAssessment`) validated by Pydantic.
- **Sprint 1 Acceptance Criteria:**
  1. `terraform validate` and `pytest` pass 100%.
  2. Cold `spinup.sh` reaches HTTP 200 `/health` in < 4 minutes without C++ compilation.
  3. Live eval across 3 synthetic non-PHI cases achieves 3/3 Pydantic JSON schema pass rate and logs throughput (`tok/s`) and latency to `evals/sprint1_baseline.json`.
  4. `teardown.sh` destroys all AWS resources (`audit-aws-clean.sh` passes with 0 leftovers) and `check-secrets.sh --all` passes before pushing to public GitHub.

### Sprint 2 (Complete): Grounded RAG, Multi-Model Routing & Audit Persistence
- **Infra:** Private AES256-encrypted S3 bucket (`bucket_prefix = "ortho-agent-lab-corpus-"`, `force_destroy = true`) for orthopedic/biochemistry reference corpora + `PAY_PER_REQUEST` encrypted DynamoDB table (`ortho-agent-lab-inference-audit`) for SHA-256 prompt-redacted structured inference audit logs + asymmetric horizontal CPU serving pool (`1x m5.large` fast tier + `3x m5.large` biomedical replicas = `4 / 9` EC2 sandbox cap).
- **Model Routing & Urgency Guardrails:** Deterministic red-flag/calculator urgency calibration (`src/ortho_agent/router.py`) + complexity-aware routing between `Qwen2.5-1.5B-Instruct` (`Q4_K_M`, ~7.7 tok/s) for routine trauma scoring and `MedGemma-1.5-4B-IT` (`Q4_K_M`, ~3.5 tok/s) for RANK/RANKL/OPG & Wnt/Sclerostin biochemical reasoning.
- **Eval:** 15-case synthetic golden benchmark (`data/cases/sprint2_golden_cases.json` -> `evals/sprint2_results.json`) achieving `15 / 15` (`100%`) schema validity, `15 / 15` (`100%`) urgency accuracy, `15 / 15` S3 corpus groundings, and `15 / 15` verified DynamoDB audit records.

### Sprint 3 (Next Active Sprint): Off-Sandbox Domain Fine-Tuning (LoRA -> GGUF -> AWS Deploy)
- **Training Plane (Off-Sandbox):** Train QLoRA/LoRA adapter on synthetic orthopedic & bone-remodeling Q&A/JSON reasoning using free Kaggle/Colab T4 GPUs.
- **Artifact Registry:** Merge adapter, quantize to `Q4_K_M` GGUF, and push to Hugging Face Hub (`Zainul123`).
- **Serving Plane:** Deploy fine-tuned GGUF into the exact same Terraform stack by changing only `TF_VAR_model_gguf_url`, then A/B benchmark against Sprint 1/2 baselines.

### Sprint 4: Enterprise Hardening & Cold-DR Drill
- **Zero-Trust:** Replace direct `/32` public IP exposure with AWS SSM port forwarding or API Gateway + private/restricted origin.
- **Safety Guardrails:** Automated deterministic red-flag escalation gate (Compartment Syndrome, Cauda Equina, open fracture sepsis) + <3-minute fresh-sandbox Disaster Recovery drill.
