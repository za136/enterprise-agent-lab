# Architecture Decision Records & Infra Logbook (`INFRA_DECISIONS.md`)

> This logbook documents **what** we built, **why** we chose it, and **which alternatives we rejected**—so any engineer or AI agent joining the project understands the reasoning behind every layer.

---

## ADR-001: Dedicated Repo, Multi-Agent Rules & Progressive-Disclosure Skills
- **Context:** The workstation had no Terraform or Docker installed locally, and cloud sandboxes wipe every ~4 hours. We need zero session/agent lock-in and minimal token waste.
- **Decision:**
  - Isolate the lab in `/home/zabedin/enterprise-agent-lab` (never `$HOME`, avoiding `.aws`/`.ssh` exposure).
  - Maintain `AGENTS.md` with `GEMINI.md -> AGENTS.md` and `CLAUDE.md -> AGENTS.md` symlinks, plus `HANDOFF.md` for live cross-session state.
  - Package operational runbooks (`sandbox-preflight`, `stack-spinup`, `backup-and-teardown`) in `.agents/skills/` and skip heavy always-on MCP servers in Sprint 1.
- **Why This Wins:** Antigravity workspace skills use progressive disclosure (only name + 1-line description load at startup), whereas MCP servers inject dozens of tool schemas into every prompt. Local `aws` CLI v2 + `terraform` in `~/.local/bin` (no `sudo` required) are faster and deterministic.
- **Rejected Alternatives:** Installing global AWS MCP servers on Day 1 (unnecessary context overhead for Sprint 1).

## ADR-002: `m5.large` CPU Inference + Pre-Built `llama.cpp` GHCR Container + `Qwen2.5-1.5B-Instruct` (`Q4_K_M`)
- **Context:** Pluralsight Standard Sandbox forbids GPUs, SageMaker, Bedrock, `t3.large`, and `xlarge` instances, and forbids sustained 100%-CPU abuse loops.
- **Decision:** Run `m5.large` (2 vCPU Intel Xeon with AVX-512, 8 GB RAM, 30 GB encrypted `gp3`) with Amazon Linux 2023 + Docker pulling `ghcr.io/ggml-org/llama.cpp:server` and `Qwen2.5-1.5B-Instruct` `q4_k_m.gguf` (~1.1 GB), parameterized via `var.model_gguf_url`.
- **Why This Wins:**
  - `m5.large` provides AVX-512 vector instructions that accelerate 4-bit `Q4_K_M` matrix multiplication on CPU compared to older `t2`/`t3` burstable families, and avoids `t3` CPU credit exhaustion.
  - Pulling the official GHCR container eliminates compiling `llama.cpp` from C++ source on the EC2 instance (avoiding 15-minute 100%-CPU spikes and boot delays).
  - Parameterizing `model_gguf_url` means Sprint 2/3 model swaps require zero code changes.
- **Rejected Alternatives:** Compiling `llama.cpp` via `user_data` (slow, CPU-abusive), running Python `transformers` FP16 on CPU (too slow and RAM-heavy), `t3.medium` (only 4 GB RAM, burstable CPU credits).

## ADR-003: Pragmatic Sprint 1 Networking & Zero-`.pem` Security Model
- **Context:** In a 4-hour sandbox, spinning up Private Subnets + NAT Gateways adds ~5–10 minutes to every `apply`/`destroy` cycle, while SSH `.pem` keys create secret-leak risks on a public repo.
- **Decision:**
  - Dedicated VPC (`10.42.0.0/16`) + Public Subnet + Internet Gateway (skipping NAT Gateway in Sprint 1).
  - Security Group opens TCP `8080` **strictly** to `var.allowed_cidr` (validated by Terraform to end in `/32`, injected at runtime from `.runtime/allowed_ip` via `TF_VAR_allowed_cidr`). Zero port 22 SSH ingress.
  - Ephemeral 32-byte random Bearer `--api-key` passed into `llama-server` via `TF_VAR_api_key`.
  - EC2 attaches IAM Role (`AmazonSSMManagedInstanceCore`) + enforces IMDSv2 (`http_tokens = "required"`).
- **Why This Wins:** ~90-second provisioning, zero `.pem` files on disk, defense-in-depth (`/32` IP allowlist + Bearer auth + IMDSv2), and zero SSH attack surface.
- **Rejected Alternatives:** `0.0.0.0/0` ingress (unsafe), NAT Gateway in Sprint 1 (unnecessary spin-up/teardown latency), `aws_key_pair` `.pem` SSH keys (leak hazard).

## ADR-004: Neuro-Symbolic Clinical & Biochemical Agent Design
- **Context:** Small 1.5B–4B LLMs hallucinate arithmetic, clinical risk cutoffs, and JSON syntax when unconstrained.
- **Decision:**
  - Separate deterministic clinical/biochemical math (`calculate_mirels_score`, `evaluate_ottawa_ankle_rules`, `interpret_bone_turnover_panel`) into unit-tested Python functions (`src/ortho_agent/tools.py`).
  - Ground LLM prompts with concise markdown reference cards (`data/knowledge_cards/`).
  - Enforce a flat JSON Schema (`OrthoBioAssessment`) via `llama-server`'s `response_format: { type: "json_schema" }` (GBNF grammar decoding) and validate with Pydantic v2.
- **Why This Wins:** 100% deterministic clinical scores and lab ratios, zero malformed JSON, and clear auditability. Keeping the JSON schema flat avoids nested `$defs`/union issues in GBNF compilers.
- **Rejected Alternatives:** Unstructured free-text LLM chat or letting the LLM compute Mirels' scores mentally.

## ADR-005: Hybrid Cloud MLOps for GPU-Less Sandboxes
- **Context:** Neither the local laptop nor the Pluralsight AWS sandbox has GPUs for fine-tuning.
- **Decision:** Use free external GPU environments (Kaggle/Colab T4) in Sprint 3 to train LoRA adapters and quantize to GGUF, push artifacts to Hugging Face Hub (`Zainul123`), and deploy into our ephemeral AWS Terraform stack via `var.model_gguf_url`.
- **Why This Wins:** Mirrors real enterprise separation of **Training Plane**, **Model Artifact Registry**, and **Inference Serving Plane** at $0 cost.
- **Rejected Alternatives:** CPU fine-tuning on `m5.large` (impractically slow and violates CPU-abuse constraints).

---

## Sprint 1 Measured Performance
Measured live on `ps-sandbox` (`us-east-1`, `m5.large`, `Qwen2.5-1.5B-Instruct-Q4_K_M`, `ghcr.io/ggml-org/llama.cpp:server`):

| Metric | Measured Result | Engineering Takeaway |
| :--- | :--- | :--- |
| **EC2 + Docker + GGUF Spin-Up** | `144s` (including Terraform instance replacement) | Cold boot fits comfortably inside a 4-hour disposable sandbox; AL2023 requires omitting `curl` due to `curl-minimal`. |
| **JSON Schema Pass Rate** | `3 / 3` (`100%`) | Flat GBNF-safe `OrthoBioAssessment` schema eliminated malformed JSON completely on a 1.5B model. |
| **Prompt Prefill Speed** | `33.76–34.29 tok/s` | AVX-512 on `m5.large` processes ~1.1k–1.4k grounding tokens in ~35–42s. |
| **Token Generation Speed** | `7.71–8.08 tok/s` (avg `7.87 tok/s`) | 2 vCPUs (1 physical Xeon core) is memory-bandwidth bound; avg wall latency `91.53s`. |
| **Urgency Calibration** | `1 / 3` (`CASE-ORTHO-001` matched `emergent`; `002` and `003` over-triaged as `emergent`) | **Key Discovery:** Small base-instruct models over-index on the word `"emergent"` in system prompts. In Sprint 2/3, we will move primary urgency gating into deterministic rules/router logic and fine-tune domain calibration via LoRA. |
| **Teardown Audit** | Verified `0` leftover instances/VPCs/volumes/roles | `scripts/audit-aws-clean.sh` guarantees clean sandbox exit. |
