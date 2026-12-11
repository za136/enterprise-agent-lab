# OrthoBio Agent Lab — Chronological Sprint & Mentorship Logbook (`SPRINT_LOGBOOK.md`)

> **Purpose of This Document:** While [`HANDOFF.md`](../HANDOFF.md) always reflects the *latest* live state for rapid 2-minute cold recovery and [`INFRA_DECISIONS.md`](INFRA_DECISIONS.md) records formal Architecture Decision Records (ADRs), this **Sprint Logbook** preserves our complete, chronological engineering walkthrough—what we built in each sprint, **why** we made each decision, the real-world cloud incidents we debugged live on AWS, and our measured progression from Sprint 1 onward.

---

## Sprint 1: Ephemeral AWS CPU Inference + OrthoBio Neuro-Symbolic Baseline
- **Status:** Completed & Verified on AWS (`commit 70ce230`)
- **Evaluation Artifact:** [`evals/sprint1_baseline.json`](../evals/sprint1_baseline.json)

### 1. Goal & Constraints
Prove we can build an enterprise-grade, reproducible AI serving stack and specialized **Musculoskeletal Orthopedics & Bone Biology/Biochemistry Agent** inside a disposable **4-hour Pluralsight AWS Sandbox** with **zero GPUs**, **no Bedrock/SageMaker**, **zero `.pem` SSH keys**, and **zero secret leaks** to a public GitHub repository (`za136/enterprise-agent-lab`).

### 2. What We Built & Why
- **Governance & Progressive-Disclosure Skills (`AGENTS.md`, `SPEC.md`, `HANDOFF.md`, `.agents/skills/*`):**
  - Symlinked `GEMINI.md -> AGENTS.md` and `CLAUDE.md -> AGENTS.md` so any AI coding agent follows identical sandbox and public-repo hygiene rules without lock-in.
  - Packaged operational workflows (`sandbox-preflight`, `stack-spinup`, `backup-and-teardown`) as workspace skills rather than heavy always-on MCP servers to keep prompt context lean and deterministic.
- **Public-Repo Secret Guard (`scripts/check-secrets.sh` + `.git/hooks/pre-commit`):**
  - Blocks `.tfstate*`, `*.tfvars`, `.pem`/`.key`, `.env*`, `.runtime/`, AWS keys (`AKIA*`/`ASIA*`), GitHub/HF tokens, 12-digit ARN account IDs, and literal runtime public IPs/Bearer tokens stored in `.runtime/`.
- **Ephemeral AWS CPU Serving Stack (`infra/terraform/`):**
  - Dedicated VPC (`10.42.0.0/16`), Public Subnet, Internet Gateway, `/32`-locked Security Group (TCP `8080` restricted strictly to the operator's runtime IPv4 `/32`; zero port 22 SSH ingress), IAM Role (`AmazonSSMManagedInstanceCore`), and **IMDSv2 enforced** (`http_tokens = "required"`).
  - Compute: `m5.large` (2 vCPU Intel Xeon with **AVX-512**, 8 GB RAM, 30 GB encrypted `gp3` EBS) running Amazon Linux 2023 + pre-built `ghcr.io/ggml-org/llama.cpp:server` serving `Qwen2.5-1.5B-Instruct` (`Q4_K_M` GGUF, ~1.1 GB) protected by an ephemeral 32-byte random Bearer `--api-key`.
- **Neuro-Symbolic OrthoBio Agent (`src/ortho_agent/`):**
  - **Deterministic Python Clinical/Biochemical Calculators (`tools.py`):**
    1. `calculate_mirels_score` (4–12 impending pathologic fracture risk scoring),
    2. `evaluate_ottawa_ankle_rules` (ankle & midfoot trauma radiograph decision rules),
    3. `interpret_bone_turnover_panel` (`P1NP`, `CTX`, `CTX/P1NP` ratio, `25-OH Vitamin D`, `PTH`, `DEXA T-score`).
  - **Markdown Reference Grounding (`data/knowledge_cards/`):** Secondary fracture healing & emergency red flags, RANK/RANKL/OPG & Wnt/Sclerostin bone remodeling biochemistry, and Mirels/Ottawa decision thresholds.
  - **Flat GBNF JSON Schema (`schemas.py`):** `OrthoBioAssessment` validated by Pydantic v2 with zero `$defs` or union ambiguities.

### 3. Live AWS Debugging Lessons Learned
1. **Amazon Linux 2023 `curl-minimal` Conflict:** AL2023 preinstalls `curl-minimal`, so `dnf install -y docker curl` fails with a package conflict in `user_data`. Removing `curl` from `dnf install` resolved cloud-init cleanly and brought cold-boot readiness to **144 seconds**.
2. **Small-Model Emergency Anchoring Discovery:** While `Qwen2.5-1.5B-Instruct` achieved **`3 / 3` (`100%`) valid JSON schema output**, it assigned `"urgency_tier": "emergent"` to all 3 synthetic cases (`1 / 3` = `33.3%` urgency accuracy) because small base-instruct models anchor heavily on safety warning words (`"emergent"`) in the system prompt.

### 4. Measured Sprint 1 Baseline (`m5.large`, `us-east-1`)
| Case ID | Tool Used | Schema Valid | Expected -> Actual Urgency | Keyword Recall | Wall Latency | Throughput (`tok/s`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `CASE-ORTHO-001` | `evaluate_ottawa_ankle_rules` | `True` | `emergent` -> `emergent` (Match) | `0.67` | `80.53s` | `7.82 tok/s` |
| `CASE-ORTHO-002` | `calculate_mirels_score` (`12/12`) | `True` | `urgent` -> `emergent` (Over-triaged) | `0.67` | `115.19s` | `7.71 tok/s` |
| `CASE-BIO-003` | `interpret_bone_turnover_panel` | `True` | `semi_urgent` -> `emergent` (Over-triaged) | `1.00` | `78.87s` | `8.08 tok/s` |
| **Sprint 1 Avg** | **3 synthetic non-PHI cases** | **`3 / 3` (`100%`)** | **`1 / 3` (`33.3%`)** | **`0.78`** | **`91.53s`** | **`7.87 tok/s`** |

---

## Sprint 2: S3 RAG Corpus, Redacted DynamoDB Auditing, Multi-Model Routing & Horizontal CPU Scaling
- **Status:** Completed & Verified on AWS (`commit 9c1a58b`)
- **Evaluation Artifact:** [`evals/sprint2_results.json`](../evals/sprint2_results.json)

### 1. Goal
Upgrade our single-node POC into a multi-tier enterprise platform:
1. Decouple reference knowledge into a private encrypted **AWS S3 corpus bucket** and persist PHI/prompt-redacted inference audit trails in **AWS DynamoDB**.
2. Eliminate Sprint 1's `33.3%` urgency over-triaging via **deterministic neuro-symbolic urgency guardrails**.
3. Route routine orthopedic trauma/scoring queries to `Qwen2.5-1.5B-Instruct` (`Q4_K_M`) and complex bone-biochemistry/oncology queries to **`MedGemma-1.5-4B-IT`** (`Q4_K_M`), benchmarking across an expanded **15-case golden dataset**.

### 2. What We Built & Why
- **Private Encrypted S3 Corpus (`aws_s3_bucket.knowledge_corpus` + `src/ortho_agent/grounding.py`):**
  - Uses `bucket_prefix = "ortho-agent-lab-corpus-"` (never embedding the 12-digit AWS Account ID), `AES256` SSE, all 4 `public_access_block` flags set to `true`, and `force_destroy = true` so `terraform destroy` tears down cleanly at the end of a 4-hour sandbox.
  - Added a 4th knowledge card ([`wnt_sclerostin_and_therapeutics.md`](../data/knowledge_cards/wnt_sclerostin_and_therapeutics.md)) covering canonical Wnt/`LRP5/6`/beta-catenin, osteocyte `SOST`/Sclerostin mechanotransduction, glucocorticoid osteoblast apoptosis, and antiresorptive vs. osteoanabolic mechanisms.
- **SHA-256 Prompt-Redacted DynamoDB Audit Store (`aws_dynamodb_table.inference_audit` + `src/ortho_agent/audit.py`):**
  - Serverless `PAY_PER_REQUEST` table with SSE enabled.
  - **Privacy-by-Design:** Stores `prompt_sha256` (`prompt_redacted = true`) and `vignette_char_length` alongside `tool_output`, `route_tier`, `model_id`, `llm_raw_urgency`, `final_urgency_tier`, `wall_latency_sec`, and `predicted_per_second`—never persisting raw patient vignettes in operational telemetry.
- **Deterministic Urgency Calibration & Complexity Router (`src/ortho_agent/router.py`):**
  - Hard red-flag detector locks `"emergent"` whenever Acute Compartment Syndrome, Cauda Equina, or Open Fracture/vascular compromise signs appear; otherwise derives calibrated clinical urgency (`urgent`, `semi_urgent`, `routine`) deterministically from `Mirels`, `Ottawa`, and `Bone Turnover` outputs.
  - Complexity router sends trauma/mechanical scoring (`8 / 15` cases) to `Qwen2.5-1.5B-Instruct` and metabolic bone panels, Wnt/Sclerostin, RANK/RANKL/OPG osteolysis, and borderline Mirels (`8/12`) cases (`7 / 15` cases) to `MedGemma-1.5-4B-IT`.

### 3. Live AWS Debugging & Scaling Lessons Learned
1. **CPU Memory-Bandwidth Math & Little's Law Horizontal Scaling (`1x` Fast + `3x` Biomed `m5.large`):**
   - On a 2-vCPU `m5.large`, `MedGemma-1.5-4B-IT` (`2.49 GB` GGUF) generates at **`~3.49 tok/s`** vs. **`~7.73 tok/s`** for `Qwen2.5-1.5B` (~2.7x longer service time per case) while serving `47%` (`7/15`) of routed traffic.
   - Instead of sending multiple concurrent requests to one 2-vCPU box (which thrashes CPU caches), we scaled horizontally to **`3x` `MedGemma-4B` `m5.large` replicas + `1x` `Qwen2.5-1.5B` `m5.large` node** (`4 / 9` sandbox EC2 quota, 1 single-slot worker per node). All 18 live evaluations (15 routed + 3 A/B counterfactuals) finished in **8m 03s**!
2. **Token Budget vs. Unbounded GBNF Array Loops:**
   - Tightening `max_tokens` too aggressively (`340`) truncated verbose 4B JSON right at the final `"disclaimer"` field, while raising `max_tokens` (`650`) without array bounds allowed one `1.5B` low-temperature run (`CASE-ORTHO-007`) to repeat array items until EOF.
   - **Permanent Fix:** Enforced `"maxItems": 4` (and `"minItems": 1` on workup plans) directly inside `build_llama_json_schema()` alongside `repeat_penalty = 1.12` and `max_tokens = 750`. Because `llama.cpp` compiles `maxItems` directly into GBNF grammar rules, infinite array loops became mathematically impossible (`15 / 15` schema pass rate).

### 4. Measured Sprint 2 Results (`1x` Fast + `3x` Biomed `m5.large`, `us-east-1`)

#### A. 3-Case Head-to-Head Model Comparison (`Qwen2.5-1.5B` vs. `MedGemma-1.5-4B`)
| Metric | Sprint 1 (`Qwen2.5-1.5B`) | Sprint 2 (`Qwen2.5-1.5B`) | Sprint 2 (`MedGemma-1.5-4B`) | Engineering Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **Schema Pass Rate** | `3 / 3` (`100%`) | `3 / 3` (`100%`) | `3 / 3` (`100%`) | Bounded GBNF guarantees valid JSON across both model families. |
| **Urgency Accuracy** | `1 / 3` (`33.3%`) | **`3 / 3` (`100%`)** | **`3 / 3` (`100%`)** | Deterministic guardrails + prompt calibration eliminated over-triaging. |
| **Generation Speed** | `7.87 tok/s` | **`7.73 tok/s`** | `3.49 tok/s` | `1.5B` is `2.2x` faster per generated token on `m5.large` AVX-512 CPU. |
| **Avg Wall Latency** | `91.53s` | **`35.19s`** (`2.6x` faster!) | `94.16s` | Concise prompt instructions cut `1.5B` latency from `91.5s` to `35.2s`. |
| **Keyword Recall** | `0.780` | `0.667` | **`0.780`** | `MedGemma-4B` retains richer clinical/biochemical vocabulary at smaller budgets. |

#### B. 15-Case Multi-Model Routed Golden Benchmark Summary
- **Total Cases:** `15` (`emergent`: 3, `urgent`: 3, `semi_urgent`: 6, `routine`: 3)
- **Router Split:** `8` cases -> `Qwen2.5-1.5B` (`33.15s` avg latency, `0.500` trauma keyword recall) | `7` cases -> `MedGemma-1.5-4B` (`129.27s` avg latency, **`0.953` bone-biology keyword recall** — `6 / 7` scored `1.00`!)
- **Schema Validity:** **`15 / 15` (`100%`)**
- **Calibrated Urgency Accuracy:** **`15 / 15` (`100%`)**
- **Live Data Plane Verification:** **`15 / 15` S3 corpus retrievals** + **`15 / 15` verified DynamoDB redacted audit records**
- **Clean Sandbox Exit:** `18 / 18` Terraform AWS resources destroyed; `scripts/audit-aws-clean.sh` confirmed `0` leftover EC2, VPC, EBS, IAM, S3, or DynamoDB resources.

---

## Sprint 3 (In Progress — Phase A Built & Verified Offline): Off-Sandbox Domain Fine-Tuning Pipeline (QLoRA -> GGUF -> HF Hub -> AWS A/B Benchmark)
- **Status:** Phase A Complete (`17 / 17` pytest passing; ready for user's ~10-minute Colab/Kaggle T4 GPU run + fresh-sandbox AWS A/B eval)
- **Companion Study Guide:** [`docs/ENGINEERING_LESSONS.md`](ENGINEERING_LESSONS.md) (First-principles textbook lessons on Three-Plane MLOps, Error-Driven Fine-Tuning, Train/Eval Leakage & Jaccard Guards, LoRA/QLoRA Math + T4 `fp16`, and `Q4_K_M` GGUF Quantization)

### 1. Data-Driven Hypothesis (From Sprint 2 Error Analysis)
Inspecting Sprint 2's `Qwen2.5-1.5B` misses (`0.500` avg keyword recall across the 8 trauma cases) revealed exact, actionable terminology gaps:
- Missed `fasciotomy` on compartment syndrome (`CASE-ORTHO-001`),
- Missed `cauda equina`, `mri`, `decompression` on `CASE-ORTHO-004` (distracted by Ottawa ankle output),
- Missed `antibiotics`, `debridement` on Gustilo-Anderson open fracture (`CASE-ORTHO-005`),
- Missed `mirels`, `fixation` on high-risk impending pathologic fractures (`CASE-ORTHO-002`, `CASE-ORTHO-009`).

### 2. What We Built in Sprint 3 Phase A & Why
- **Leak-Free, Production-Parity SFT Dataset Builder ([`training/build_sft_dataset.py`](../training/build_sft_dataset.py)):**
  - Generated `34` training rows ([`data/finetune/orthobio_sft_train.jsonl`](../data/finetune/orthobio_sft_train.jsonl)) and `9` held-out validation rows ([`data/finetune/orthobio_sft_val.jsonl`](../data/finetune/orthobio_sft_val.jsonl)) covering all 3 deterministic tools, all 4 urgency tiers, and all 4 knowledge cards.
  - Computes every tool output (`TOOL_REGISTRY`) and urgency tier (`derive_deterministic_urgency`) live, validates every assistant JSON against Pydantic v2 (`OrthoBioAssessment`) + GBNF `maxItems <= 4` bounds, and enforces an automated **Data Leakage Guard** (caught and forced diversification of 10 overly-similar vignettes until `max_golden_vignette_jaccard = 0.429 < 0.45`).
- **Off-Sandbox T4 GPU QLoRA + GGUF Quantization Pipeline ([`training/train_qlora_gguf.py`](../training/train_qlora_gguf.py) & [`training/OrthoBio_Sprint3_QLoRA_T4.ipynb`](../training/OrthoBio_Sprint3_QLoRA_T4.ipynb)):**
  - 4-bit NF4 QLoRA + double quantization + `paged_adamw_8bit`, `r=16, alpha=32` across all 7 attention/MLP projections, dynamic T4 `fp16` / Ampere `bf16` compute dtype, CPU FP16 `merge_and_unload()`, `llama.cpp` `Q4_K_M` quantization (~1.1 GB), local smoke test, and Hugging Face Hub upload (`Zainul123/orthobio-qwen2.5-1.5b-instruct-gguf`) via Colab/Kaggle `HF_TOKEN` secret.
- **Sprint 3 AWS A/B Benchmark Harness ([`evals/run_sprint3_ab_eval.py`](../evals/run_sprint3_ab_eval.py)) + Model ID Override (`src/ortho_agent/router.py`):**
  - Added `ORTHO_FAST_MODEL_ID` env override so DynamoDB audits tag `orthobio-qwen2.5-1.5b-instruct-q4_k_m`.
  - Automatically evaluates all 15 golden cases on the fine-tuned `1.5B` GGUF and computes before/after deltas against Sprint 2's Base `Qwen2.5-1.5B` and `MedGemma-1.5-4B` baselines.
- **Offline Unit Verification ([`tests/test_sprint3_finetune_pipeline.py`](../tests/test_sprint3_finetune_pipeline.py)):**
  - `17 / 17` pytest tests passing (Pydantic schema + GBNF bounds, zero train/eval leakage, valid `nbformat` v4 secret-free notebook, router model-ID override, and A/B delta math).

### 3. Next Execution Step (Sprint 3 Phase B — Live GPU Train + Fresh AWS Sandbox A/B Eval)
1. Upload/open [`training/OrthoBio_Sprint3_QLoRA_T4.ipynb`](../training/OrthoBio_Sprint3_QLoRA_T4.ipynb) in Google Colab or Kaggle with a **T4 GPU** + `HF_TOKEN` secret and run all cells (~10 min).
2. In a fresh 4-hour Pluralsight AWS sandbox, deploy via `TF_VAR_model_gguf_url="https://huggingface.co/Zainul123/orthobio-qwen2.5-1.5b-instruct-gguf/resolve/main/orthobio-qwen2.5-1.5b-instruct-q4_k_m.gguf" ./.agents/skills/stack-spinup/scripts/spinup.sh`.
3. Run `uv run python -u evals/run_sprint3_ab_eval.py`, record measured deltas into `docs/INFRA_DECISIONS.md` and `docs/SPRINT_LOGBOOK.md`, and run `teardown.sh`.
