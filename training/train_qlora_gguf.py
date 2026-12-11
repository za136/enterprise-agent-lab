"""Sprint 3 Off-Sandbox QLoRA Fine-Tuning & Merge Script (T4 16 GB GPU).

Designed to run on free Google Colab or Kaggle T4 GPUs (NVIDIA Turing SM 7.5, 16 GB VRAM).
Why T4-specific settings?
- T4 does NOT have native bfloat16 tensor cores, so we use `torch.float16` compute dtype.
- 4-bit NF4 QLoRA + double quantization shrinks Qwen2.5-1.5B-Instruct base weights to ~1.1 GB
  VRAM, leaving ample room for 2048-token orthopedic grounding prompts + LoRA optimizer states.
- After training, we reload the base model in FP16, call `merge_and_unload()`, and save a
  standalone Hugging Face checkpoint ready for `llama.cpp` -> `Q4_K_M` GGUF quantization.

Usage (on Colab/Kaggle GPU):
    python training/train_qlora_gguf.py \
        --train-jsonl data/finetune/orthobio_sft_train.jsonl \
        --val-jsonl data/finetune/orthobio_sft_val.jsonl \
        --output-dir outputs/orthobio-qwen2.5-1.5b-merged
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA fine-tune Qwen2.5-1.5B-Instruct for OrthoBio.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--train-jsonl", default="data/finetune/orthobio_sft_train.jsonl")
    parser.add_argument("--val-jsonl", default="data/finetune/orthobio_sft_val.jsonl")
    parser.add_argument("--adapter-dir", default="outputs/orthobio-qwen2.5-1.5b-lora")
    parser.add_argument("--output-dir", default="outputs/orthobio-qwen2.5-1.5b-merged")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for QLoRA fine-tuning. Run this script on a free "
            "Google Colab or Kaggle T4 GPU (never on AWS sandbox CPU nodes)."
        )

    gpu_name = torch.cuda.get_device_name(0)
    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Detected GPU: {gpu_name} | compute_dtype={compute_dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    print(f"Loading base model in 4-bit NF4 QLoRA: {args.base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    dataset = load_dataset(
        "json",
        data_files={"train": args.train_jsonl, "validation": args.val_jsonl},
    )

    sft_config = SFTConfig(
        output_dir=args.adapter_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        logging_steps=2,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=not use_bf16,
        bf16=use_bf16,
        optim="paged_adamw_8bit",
        max_length=args.max_seq_length,
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    print("Starting QLoRA supervised fine-tuning...")
    trainer.train()

    adapter_path = Path(args.adapter_dir) / "final_adapter"
    trainer.model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"Saved LoRA adapter to {adapter_path}")

    # Free 4-bit training model before merging in FP16 so we never OOM on 16 GB T4
    del trainer
    del model
    torch.cuda.empty_cache()

    print("Reloading base model in FP16 and merging LoRA weights (W' = W + (alpha/r) * B @ A)...")
    base_fp16 = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="cpu",
    )
    merged = PeftModel.from_pretrained(base_fp16, adapter_path)
    merged = merged.merge_and_unload()

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)
    print(f"Saved merged FP16 Hugging Face model to {output_path}")


if __name__ == "__main__":
    main()
