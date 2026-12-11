# OrthoBio Agent Lab — Enterprise AI Engineering Lessons (`ENGINEERING_LESSONS.md`)

> **How to Use This Study Guide:** While [`SPRINT_LOGBOOK.md`](SPRINT_LOGBOOK.md) records *what* we built chronologically and [`INFRA_DECISIONS.md`](INFRA_DECISIONS.md) records *architectural decisions (ADRs)*, this document is your **first-principles textbook**. Every time we introduce a new ML, MLOps, or AWS platform concept, we break it down from zero: **what it is, why it exists, the math/mechanics under the hood, what breaks in real production, and how we applied it in this repo.**

---

## Lesson 1: Why Enterprises Separate the Training Plane, Artifact Registry, and Serving Plane

### The Problem
A common beginner mistake is trying to train models, store weights, and serve live traffic on the exact same server. In our lab, our Pluralsight AWS sandbox has **zero GPUs** and **wipes every 4 hours**. Even in a Fortune 500 company with unlimited budget, you still never mix training and serving:
- **Training** needs bursty, high-VRAM GPU compute (T4 / L4 / A100 / H100) for minutes or hours, then shuts down.
- **Serving** needs predictable, low-cost, high-uptime compute (in our case, AWS `m5.large` AVX-512 CPU nodes) pulling an **immutable, versioned artifact**.

### The Three-Plane Architecture We Built
```text
[Training Plane: Colab/Kaggle T4 GPU]
        │  trains QLoRA, merges FP16, quantizes to Q4_K_M GGUF
        ▼
[Model Artifact Registry: Hugging Face Hub (Zainul123)]
        │  immutable versioned URL (zero code changes to promote!)
        ▼
[Serving Plane: Ephemeral AWS Terraform m5.large + llama.cpp]
        │  injects TF_VAR_model_gguf_url at spin-up
        ▼
[Evaluation & Audit Plane: 15-Case Golden Set + S3 RAG + DynamoDB]
```

**Key Enterprise Lesson:** Notice that deploying our fine-tuned Sprint 3 model into AWS requires **zero edits to Terraform**! We only pass a new `TF_VAR_model_gguf_url` at runtime. That is **immutable artifact promotion** — the exact pattern used in production CI/CD for containers and ML models.

---

## Lesson 2: Error-Driven Fine-Tuning (Never Fine-Tune Blindly!)

### Why Did We Decide to Fine-Tune in Sprint 3?
In real engineering, you **never** fine-tune a model just because it sounds cool. You always **measure a baseline first**, inspect the exact failure modes, and prove that fine-tuning solves a measured bottleneck.

Here is the exact diagnostic evidence from our Sprint 2 AWS benchmark ([`evals/sprint2_results.json`](../evals/sprint2_results.json)):
- **`Qwen2.5-1.5B-Instruct` (`Q4_K_M`) on `m5.large`:**
  - **Speed:** `7.73 tok/s`, **`33–35s` avg latency** (`2.7x–3.9x` faster than 4B!).
  - **Failure Mode:** Only **`0.500` keyword recall** across the 8 trauma cases. Specifically:
    - Missed `"fasciotomy"` on acute compartment syndrome (`CASE-ORTHO-001`).
    - Missed `"cauda equina"`, `"mri"`, `"decompression"` on `CASE-ORTHO-004` (it got distracted by the Ottawa ankle tool output and forgot to prioritize the spinal emergency!).
    - Missed `"antibiotics"`, `"debridement"` on Gustilo-Anderson open fracture (`CASE-ORTHO-005`).
    - Missed `"mirels"`, `"fixation"` on high-risk impending pathologic fractures (`CASE-ORTHO-002`, `CASE-ORTHO-009`).
- **`MedGemma-1.5-4B-IT` (`Q4_K_M`) on `m5.large`:**
  - **Quality:** **`0.953` keyword recall** on bone-biology cases (`6 / 7` scored `1.00`).
  - **Cost/Latency:** Only `3.49 tok/s`, **`94–129s` latency**.

**Our Sprint 3 Scientific Hypothesis:**
> If we fine-tune the fast `1.5B` model on a clean, domain-specific orthopedic trauma & bone-remodeling JSON dataset, we can keep **`1.5B` CPU latency (`~33s`)** while lifting its domain terminology recall toward **`4B` quality**!

---

## Lesson 3: Train/Eval Data Leakage & Automated Leakage Guards

### What Is Data Leakage?
Imagine a teacher gives a student the **exact 15 exam questions** to memorize the night before the test, and the student scores 100%. Did the student learn orthopedics, or did they just memorize the test?
In ML, **train/eval data leakage** happens when training examples copy or closely paraphrase your benchmark test cases. Your evaluation metrics look amazing, so you ship to production — and the model fails on real unseen cases.

### How We Prevented Leakage in `training/build_sft_dataset.py`
1. **Disjoint Case IDs:** Training/validation uses `TRAIN-ORTHO-*` / `TRAIN-BIO-*`; the 15 golden test cases (`CASE-ORTHO-*` / `CASE-BIO-*`) are strictly frozen and never touched during training.
2. **Different Scenarios:** Every training example uses different patient ages, injury mechanisms (e.g., motorcyclist forearm, rugby calf, roofer fall, spinal cord bedrest), anatomical sites, and lab numbers.
3. **Automated Jaccard Similarity Gate:** We wrote a real algorithmic guard (`jaccard_similarity(train_vignette, golden_vignette) < 0.45`) inside both [`training/build_sft_dataset.py`](../training/build_sft_dataset.py) and [`tests/test_sprint3_finetune_pipeline.py`](../tests/test_sprint3_finetune_pipeline.py).
   - **Formula:**
     $$\text{Jaccard}(A, B) = \frac{|A \cap B|}{|A \cup B|}$$
     where $A$ and $B$ are the sets of lowercase words in each vignette.
   - **Real Catch During Our Build:** On our first run, our guard actually **failed the build** because `TRAIN-ORTHO-013` and `TRAIN-ORTHO-015` had similarity `0.46–0.49` with golden cases! We rewrote 10 vignettes to be genuinely distinct until `max_golden_vignette_jaccard = 0.429 < 0.45` (mostly shared clinical units like `ng/mL`, `pg/mL`, `DEXA T-score`).
4. **Train/Validation Split (`34 train` / `9 val`):** During GPU training, `SFTTrainer` evaluates `eval_loss` on the 9 held-out validation examples after every epoch and saves the checkpoint with the lowest `eval_loss` (`load_best_model_at_end=True`) so we detect overfitting automatically.

---

## Lesson 4: Production-Parity SFT Formatting & Neuro-Symbolic Grounding

### Why Format Parity Matters
A subtle bug in LLM fine-tuning is **train-serve skew**: training the model on simple `{"question": "...", "answer": "..."}` pairs when your production agent actually sends a multi-section prompt containing:
1. `_SYSTEM_PROMPT`
2. Patient vignette
3. `Deterministic Tool Output (...)` JSON
4. `Deterministic Triage Guidance`
5. `Grounded Reference Knowledge` markdown cards
6. A request for strict flat `OrthoBioAssessment` JSON

In [`training/build_sft_dataset.py`](../training/build_sft_dataset.py), every single training row:
- Calls `TOOL_REGISTRY[tool_name](**tool_args)` live (zero hand-computed math!),
- Calls `derive_deterministic_urgency(...)` live,
- Loads the exact markdown cards via `load_grounding_cards(...)`,
- Validates the target assistant JSON against `OrthoBioAssessment.model_validate(...)` AND checks `len(red_flags_detected) <= 4` and `1 <= len(imaging_and_workup_plan) <= 4` (matching our Sprint 2 GBNF `maxItems: 4` schema!).

Because train and serve formats match 100%, every gradient step teaches the model the exact behavior needed in production.

---

## Lesson 5: How LoRA & QLoRA Work Under the Hood (and Why T4 GPUs Need `fp16`)

### 1. Why Full Fine-Tuning Fails on a 16 GB T4 GPU
A 1.5B parameter model in 32-bit float (`FP32`) takes:
- Weights: `1.5B × 4 bytes = 6 GB`
- Gradients: `6 GB`
- AdamW optimizer states (momentum + variance): `12 GB`
- Activations for 2048-token sequences: `~6–10 GB`
- **Total: ~30+ GB VRAM** -> instant **OOM (Out of Memory)** crash on a 16 GB T4!

### 2. How LoRA (Low-Rank Adaptation) Solves It
Instead of updating all 1.5 billion weights $W \in \mathbb{R}^{d \times k}$, **LoRA** freezes $W$ and injects two tiny trainable matrices $A \in \mathbb{R}^{r \times k}$ and $B \in \mathbb{R}^{d \times r}$ where rank $r \ll \min(d, k)$ (we use **`r = 16`**):
$$W' = W + \frac{\alpha}{r} \cdot (B \cdot A)$$
- We set `lora_alpha = 32`, so the scaling factor $\frac{\alpha}{r} = \frac{32}{16} = 2.0$.
- $B$ is initialized to zeros and $A$ to random Gaussian noise, so at step 0, $B \cdot A = 0$ and the model starts identical to the base model.
- We target all 7 linear projections per Transformer block (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), training only **~1.2% of total parameters** (~18M trainable params instead of 1.5B)!

### 3. How QLoRA Makes It Even Smaller (4-Bit NF4 + Double Quantization)
**QLoRA** (Dettmers et al., 2023) adds three memory breakthroughs:
1. **4-bit NormalFloat (`NF4`):** Frozen base weights are stored in 4-bit precision using quantization bins matched to a normal distribution (which neural network weights naturally follow). `1.5B × 0.5 bytes ≈ 0.8–1.1 GB VRAM`!
2. **Double Quantization (`bnb_4bit_use_double_quant=True`):** Even the quantization scaling constants themselves are quantized from 32-bit to 8-bit, saving another ~0.4 bits per parameter.
3. **Paged AdamW 8-bit (`optim="paged_adamw_8bit"`):** Stores optimizer states in 8-bit and pages spikes to CPU RAM if VRAM ever gets tight.

### 4. Critical Hardware Detail: Why `fp16` on T4 (Not `bf16`)
- Free Google Colab & Kaggle GPUs are usually **NVIDIA Tesla T4** (Turing architecture, Compute Capability **7.5**).
- Hardware `bfloat16` (`bf16`) tensor cores were only introduced in **Ampere (SM 8.0+)** like A100/L4/RTX 3090.
- In [`training/train_qlora_gguf.py`](../training/train_qlora_gguf.py), we dynamically check `torch.cuda.is_bf16_supported()` so it automatically uses **`torch.float16`** on a T4 and **`torch.bfloat16`** if you ever upgrade to an L4/A100!

---

## Lesson 6: Adapter Merging -> GGUF Conversion -> `Q4_K_M` Quantization

### Step 1: Why Merge Before Quantizing?
During training, the base weights are in 4-bit NF4 and the LoRA adapter $(A, B)$ is in FP16. You should **never** merge directly into 4-bit weights (double rounding error!). Instead, our script:
1. Deletes the 4-bit training model and calls `torch.cuda.empty_cache()` so the 16 GB T4 doesn't OOM.
2. Reloads the clean **FP16** base model on CPU RAM.
3. Calls `merged = PeftModel.from_pretrained(base_fp16, adapter_path).merge_and_unload()`, which computes $W' = W + \frac{\alpha}{r} B A$ cleanly in 16-bit precision and produces a single standalone model with **zero runtime LoRA overhead**.

### Step 2: What Is GGUF & Why `Q4_K_M`?
- **GGUF** (Georgi Gerganov Unified Format) is `llama.cpp`'s single-file binary format containing both the quantized tensors AND the tokenizer/chat-template metadata.
- **`Q4_K_M`** ("4-bit K-quant, Medium") is a **mixed-precision** quantization scheme:
  - Most FFN weight blocks use 4-bit super-blocks (`Q4_K`) for maximum memory-bandwidth speed on CPU.
  - Sensitive layers (like `attention.wv`, `feed_forward.w2`, and output embeddings) are automatically promoted to **6-bit (`Q6_K`)** so clinical terminology and JSON reasoning stay sharp!
- **Result:** A `3.1 GB` FP16 model shrinks to **`~1.1 GB`**, fitting comfortably in AWS `m5.large` RAM (8 GB) and streaming at **`~7.7 tok/s`** over AVX-512!

---

## Lesson 7: Scientific A/B Benchmarking on AWS

Once the T4 notebook pushes `orthobio-qwen2.5-1.5b-instruct-q4_k_m.gguf` to Hugging Face Hub (`Zainul123`), we run [`evals/run_sprint3_ab_eval.py`](../evals/run_sprint3_ab_eval.py) on our ephemeral AWS stack. It automatically computes:
1. **Trauma 8-Case Delta:** Fine-tuned `1.5B` vs. Sprint 2 Base `1.5B` (target: lift keyword recall from `0.500` toward `>=0.85` while keeping `~33s` latency!).
2. **Biomed 7-Case Gap & Speedup:** Fine-tuned `1.5B` vs. `MedGemma-1.5-4B` (measures how close a fine-tuned `1.5B` gets to `4B`'s `0.953` recall at `~3x` faster CPU latency!).
3. **Full Auditability:** Every run still passes through S3 RAG grounding, bounded GBNF JSON grammar, deterministic urgency guardrails, and SHA-256 prompt-redacted DynamoDB auditing.
