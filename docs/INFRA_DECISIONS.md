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

---

## ADR-006: Asymmetric Horizontal CPU Replica Scaling (`1x Qwen2.5-1.5B` + `3x MedGemma-1.5-4B`) & Bounded GBNF Arrays
- **Context:** In Sprint 2 live testing on `m5.large` (2 vCPUs), `Qwen2.5-1.5B-Instruct` (`Q4_K_M`, 1.1 GB) generated at `~7.7–8.1 tok/s` (`~28–35s` avg latency), whereas `MedGemma-1.5-4B-IT` (`Q4_K_M`, 2.49 GB) generated at `~3.4–3.6 tok/s` (`~90–200s` latency depending on grounding card count)—roughly `2.5–3x` longer service time per node while handling `7 / 15` (`47%`) of routed traffic. In addition, an unbounded JSON array (`items: {type: string}` without `maxItems`) allowed a `1.5B` request at low temperature to loop array elements until hitting `max_tokens`.
- **Decision:**
  1. Scale `aws_instance.biomed_node` horizontally via `var.biomed_replica_count = 3` (`1` fast `m5.large` + `3` biomed `m5.large` replicas = `4 / 9` sandbox EC2 limit) and dispatch strictly **1 concurrent request per 2-vCPU instance** across a worker queue.
  2. Enforce `"maxItems": 4` (and `"minItems": 1` on workup plans) directly inside `build_llama_json_schema()` alongside `repeat_penalty = 1.12`.
- **Why This Wins:**
  - By Little's Law, matching a `~3x` slower specialist tier with `3` horizontal replicas equalizes tier completion time (~8 minutes total for all 15 routed cases + 3 counterfactuals) without ever oversubscribing threads on a 2-vCPU CPU node.
  - `llama.cpp` compiles `maxItems` directly into GBNF production rules, making infinite JSON array loops impossible at token-sampling time (`15 / 15` schema pass rate).
- **Rejected Alternatives:** Sending multiple concurrent HTTP requests to a single 2-vCPU `m5.large` (causes severe CPU cache/thread contention) or truncating `max_tokens` to `<350` (causes EOF mid-JSON on detailed 4B clinical explanations).

## ADR-007: Private Encrypted S3 Knowledge Corpus & SHA-256 Prompt-Redacted DynamoDB Audit Store
- **Context:** Enterprise clinical/biomedical AI platforms must decouple reference knowledge from container images and maintain immutable inference audit trails without storing raw patient vignettes/PHI in operational telemetry tables—while still tearing down cleanly before a 4-hour sandbox wipe.
- **Decision:**
  - Provision `aws_s3_bucket.knowledge_corpus` with `bucket_prefix = "ortho-agent-lab-corpus-"` (never embedding the 12-digit AWS Account ID), `force_destroy = true`, `aws_s3_bucket_public_access_block` (all 4 public blocks enabled), and `AES256` SSE. `spinup.sh` syncs `data/knowledge_cards/*.md` on boot.
  - Provision `aws_dynamodb_table.inference_audit` (`PAY_PER_REQUEST`, SSE enabled) storing tool outputs, model route, raw vs calibrated urgency, latency/throughput, and **`prompt_sha256` (`prompt_redacted = true`)**—never raw prompt or vignette strings.
- **Why This Wins:** Zero public bucket risk, zero Account-ID leakage, zero raw-text/PHI persistence in audit storage, and instant `terraform destroy` cleanup (`audit-aws-clean.sh` verifies `0` leftover S3 buckets and `0` leftover DynamoDB tables).

## ADR-008: Deterministic Neuro-Symbolic Urgency Calibration Guardrails
- **Context:** Sprint 1 revealed that `1.5B` base instruct models over-triaged `100%` of cases as `"emergent"` (`1 / 3` accuracy).
- **Decision:** Implement `derive_deterministic_urgency` and `calibrate_assessment_urgency` in `src/ortho_agent/router.py`: hard red-flag pattern detection (Compartment Syndrome, Cauda Equina, Open Fracture/vascular compromise) locks `"emergent"` as an unbreakable safety floor, while non-red-flag cases derive calibrated urgency tiers deterministically from `calculate_mirels_score`, `evaluate_ottawa_ankle_rules`, and `interpret_bone_turnover_panel` outputs—recording both `llm_raw_urgency` and `final_urgency_tier` in DynamoDB.
- **Why This Wins:** Raised urgency accuracy from **`33.3%` (`1/3`) in Sprint 1 to `100.0%` (`15/15`) in Sprint 2** across all 4 urgency tiers (`emergent`, `urgent`, `semi_urgent`, `routine`) while preserving full auditability.

---

## Sprint 2 Measured Performance
Measured live on `ps-sandbox` (`us-east-1`, `1x` fast `m5.large` + `3x` biomed `m5.large`, S3 corpus + DynamoDB audit active):

| Metric | `Qwen2.5-1.5B-Instruct` (`Q4_K_M`) | `MedGemma-1.5-4B-IT` (`Q4_K_M`) | 15-Case Routed System (`8` Fast / `7` Biomed) |
| :--- | :--- | :--- | :--- |
| **Cold Boot to `/health` 200** | `145s` | `132–155s` (2.49 GB GGUF) | `4 / 4` `m5.large` nodes `Online` in SSM |
| **JSON Schema Pass Rate** | `3 / 3` (`100%` A/B), `8 / 8` (`100%` routed) | `3 / 3` (`100%` A/B), `7 / 7` (`100%` routed) | **`15 / 15` (`100%`)** via bounded GBNF |
| **Token Generation Speed** | `7.73 tok/s` avg (`7.60–8.12 tok/s`) | `3.49 tok/s` avg (`3.37–3.54 tok/s`) | `5.78 tok/s` blended avg |
| **Avg Wall Latency / Case** | **`35.19s`** (A/B) / `33.15s` (routed) | `94.16s` (A/B) / `129.27s` (routed) | `78.01s` per-case (`8m 03s` total wall clock for 18 runs!) |
| **Domain Keyword Recall** | `0.667` (A/B) / `0.500` (routed trauma) | **`0.780`** (A/B) / **`0.953`** (`6/7` scored `1.00` on bone biology!) | **`0.711`** overall (clear Sprint 3 LoRA target for `1.5B` trauma recall!) |
| **Urgency Calibration** | `3 / 3` (`100%`) | `3 / 3` (`100%`) | **`15 / 15` (`100%`)** across all 4 urgency tiers |
| **Data Plane Verification** | S3 grounded | S3 grounded | **`15 / 15` S3 grounded + `15 / 15` DynamoDB redacted audits** |

---

## ADR-009: Leak-Free Production-Parity SFT Dataset & Standard HF QLoRA -> `Q4_K_M` GGUF Pipeline (Sprint 3)
- **Context:** Sprint 2 proved `Qwen2.5-1.5B-Instruct` runs `2.7x–3.9x` faster on `m5.large` CPU (`33–35s`) than `MedGemma-1.5-4B` (`94–129s`), but achieved only `0.500` domain keyword recall across the 8 trauma cases (missing `fasciotomy`, `cauda equina`/`decompression`, `antibiotics`/`debridement`, and `mirels`/`fixation`). Our Pluralsight AWS sandbox has no GPUs and wipes every 4 hours.
- **Decision:**
  1. Build a deterministic, Pydantic-verified SFT dataset generator (`training/build_sft_dataset.py` -> `34` train + `9` val JSONL) using the exact production `_SYSTEM_PROMPT`, live `TOOL_REGISTRY` outputs, grounding cards, and bounded `OrthoBioAssessment` JSON—guarded by an automated **Data Leakage Check** (`case_id` disjointness + word-Jaccard similarity `< 0.45` against all 15 golden cases).
  2. Train via standard HuggingFace `transformers` + `peft` + `trl` (`SFTTrainer`) + `bitsandbytes` 4-bit NF4 QLoRA (`r=16, alpha=32`, all 7 linear layers, dynamic `fp16` for T4 SM 7.5) in a reproducible notebook (`training/OrthoBio_Sprint3_QLoRA_T4.ipynb`), merge in CPU FP16 (`merge_and_unload()`), quantize to `Q4_K_M` GGUF via `llama.cpp`, and publish to Hugging Face Hub (`Zainul123/orthobio-qwen2.5-1.5b-instruct-gguf`).
  3. Promote the fine-tuned model into AWS with **zero Terraform edits** via `TF_VAR_model_gguf_url` and `ORTHO_FAST_MODEL_ID`, then benchmark before/after deltas via `evals/run_sprint3_ab_eval.py`.
- **Why This Wins:** Zero train/eval leakage, zero train-serve prompt skew, zero fragile custom-kernel dependency breakage on Colab/Kaggle T4s, and true immutable artifact promotion across Training Plane -> HF Hub -> AWS Serving Plane.
- **Rejected Alternatives:** Training on the 15 golden eval cases (causes severe data leakage), fine-tuning on AWS CPU nodes (violates sandbox CPU-abuse rules), or hardcoding the new model URL into Terraform (breaks rollback/A-B flexibility).
