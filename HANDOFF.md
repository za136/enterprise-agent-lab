# HANDOFF.md — Live Session State & Continuity

> **Read first (2026-12-14):** [`CLAUDE_FEEDBACK.md`](CLAUDE_FEEDBACK.md) (an architecture review of this repo,
> with a scorecard, a target architecture, a re-planned roadmap and a checklist), then
> [`docs/reviews/2026-12-14-cross-project-review.md`](docs/reviews/2026-12-14-cross-project-review.md):
> a cross-project review against orthoagent, MedOS and the website. Key points:
> - the red-flag detector ignores negation (a verified bug);
> - the Sprint 2 headline metrics are circular;
> - **fix the eval (review §5 Phase 0, L-1..L-5) before running Sprint 3 Phase B.**
>
> Its open questions (§9) are for the owner. Nothing in it is decided yet.

- **Active Sprint:** **Sprint 3 — Phase A Complete** (Off-Sandbox QLoRA Dataset, T4 Training/GGUF Notebook, A/B Eval Harness & Teaching Curriculum Built & Verified Offline) -> Ready for **Sprint 3 Phase B** (Run T4 Colab/Kaggle Notebook -> Push GGUF to HF Hub `Zainul123` -> Fresh AWS Sandbox A/B Benchmark)
- **Cloud Status:** `DESTROYED` (Verified **0** active EC2 instances via `preflight.sh`; previous sandbox reached `4h 31m` age, so start a **fresh 4-hour Pluralsight AWS sandbox** before Phase B AWS spin-up!)
- **Test Suite Status:** `17 / 17` `pytest` unit tests passing (`uv run pytest -v`)
- **Teaching Curriculum:** [`docs/ENGINEERING_LESSONS.md`](docs/ENGINEERING_LESSONS.md) (First-principles study guide for Sprints 1–3)
- **Repository:** Public GitHub `za136/enterprise-agent-lab` (`main`)

---

## Sprint 3 Completion Checklist
- [x] **Sprint 3 Phase A (Error Analysis & Leak-Free SFT Dataset):** `training/build_sft_dataset.py` generated `34` train + `9` val production-parity JSONL rows (`data/finetune/orthobio_sft_{train,val}.jsonl`), 100% Pydantic v2 + GBNF `maxItems <= 4` validated, automated Data Leakage Guard passed (`max_golden_vignette_jaccard = 0.429 < 0.45`).
- [x] **Sprint 3 Phase A (Off-Sandbox T4 QLoRA -> `Q4_K_M` GGUF Pipeline):** Created `training/train_qlora_gguf.py` and `training/OrthoBio_Sprint3_QLoRA_T4.ipynb` (4-bit NF4 QLoRA, `r=16, alpha=32`, T4 `fp16` compute, CPU FP16 merge, `llama.cpp` `Q4_K_M` quantization, smoke test, and `HF_TOKEN`-guarded push to `Zainul123/orthobio-qwen2.5-1.5b-instruct-gguf`).
- [x] **Sprint 3 Phase A (A/B Eval Harness & Tests):** Created `evals/run_sprint3_ab_eval.py`, added `ORTHO_FAST_MODEL_ID` override in `src/ortho_agent/router.py`, added `tests/test_sprint3_finetune_pipeline.py` (`17 / 17` passing), and wrote full teaching lessons in `docs/ENGINEERING_LESSONS.md`.
- [ ] **Sprint 3 Phase B (GPU Training — ~10 min):** Run `training/OrthoBio_Sprint3_QLoRA_T4.ipynb` on a free Google Colab or Kaggle **T4 GPU** with `HF_TOKEN` stored in Colab/Kaggle Secrets to publish `Zainul123/orthobio-qwen2.5-1.5b-instruct-gguf`.
- [ ] **Sprint 3 Phase B (Live AWS A/B Benchmark):** In a **fresh** Pluralsight AWS sandbox, deploy the fine-tuned GGUF via `TF_VAR_model_gguf_url` and run `evals/run_sprint3_ab_eval.py`, then tear down cleanly and commit `evals/sprint3_ab_results.json`.

---

## How to Run Sprint 3 Phase B (Step-by-Step)

### Part 1: Train & Publish GGUF on Free Colab / Kaggle T4 GPU (~10 minutes)
1. Open Google Colab (or Kaggle Notebooks), select **Runtime -> Change runtime type -> T4 GPU**.
2. Open/upload [`training/OrthoBio_Sprint3_QLoRA_T4.ipynb`](training/OrthoBio_Sprint3_QLoRA_T4.ipynb) (or open directly from GitHub `za136/enterprise-agent-lab`).
3. Add your Hugging Face **write** token in Colab Secrets (key icon on left sidebar) as `HF_TOKEN` (never paste raw tokens into cells!).
4. Run all cells. It clones the repo, trains QLoRA (~4–5 min), merges FP16, builds `llama-quantize`, quantizes to `Q4_K_M` (~1.1 GB), smoke-tests JSON output, and pushes to `Zainul123/orthobio-qwen2.5-1.5b-instruct-gguf`.

### Part 2: Deploy Fine-Tuned GGUF on Fresh AWS Sandbox & Run A/B Benchmark
1. Refresh `ps-sandbox` AWS credentials for a fresh 4-hour sandbox and run preflight:
   ```bash
   ./.agents/skills/sandbox-preflight/scripts/preflight.sh
   ```
2. Spin up AWS stack with your fine-tuned GGUF injected (zero Terraform code changes!):
   ```bash
   TF_VAR_enable_biomed_node=false \
   TF_VAR_model_gguf_url="https://huggingface.co/Zainul123/orthobio-qwen2.5-1.5b-instruct-gguf/resolve/main/orthobio-qwen2.5-1.5b-instruct-q4_k_m.gguf" \
     ./.agents/skills/stack-spinup/scripts/spinup.sh
   ```
   *(Tip: Setting `TF_VAR_enable_biomed_node=false` spins up just `1x m5.large` + S3 + DynamoDB in ~2.5 min since we already have Sprint 2's `MedGemma-4B` baseline saved in `evals/sprint2_results.json`!)*
3. Run the Sprint 3 A/B benchmark across all 15 golden cases:
   ```bash
   set -a && source .runtime/endpoint.env && set +a
   ORTHO_FAST_MODEL_ID="orthobio-qwen2.5-1.5b-instruct-q4_k_m" \
     uv run python -u evals/run_sprint3_ab_eval.py
   ```
4. Tear down all AWS resources and verify zero leftovers:
   ```bash
   ./.agents/skills/backup-and-teardown/scripts/teardown.sh
   ```

---

## Baseline Reference to Beat (From `evals/sprint2_results.json`)
- **Base `Qwen2.5-1.5B-Instruct` (`Q4_K_M`):** `33.15s` avg latency (`7.73 tok/s`), **`0.500`** avg keyword recall on the 8 trauma cases (`0.667` on 3-case A/B).
- **`MedGemma-1.5-4B-IT` (`Q4_K_M`):** `129.27s` avg latency (`3.49 tok/s`), **`0.953`** avg keyword recall on the 7 bone-biology cases (`0.780` on 3-case A/B).
- **Sprint 3 Goal:** Keep `~33s` `1.5B` CPU latency while lifting trauma keyword recall from `0.500` -> `>=0.85` and narrowing the bone-biology recall gap against `MedGemma-4B`!
