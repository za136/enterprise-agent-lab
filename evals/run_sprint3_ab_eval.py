"""Sprint 3 Live AWS A/B Benchmark: Fine-Tuned OrthoBio-Qwen2.5-1.5B vs Sprint 2 Baselines.

Runs our QLoRA fine-tuned `Q4_K_M` GGUF deployed on AWS `m5.large` (via `TF_VAR_model_gguf_url`)
across all 15 Sprint 2 golden cases (`force_route="fast_1_5b"`), persists redacted audit records
to DynamoDB, and computes exact before-vs-after deltas against:
  1. Base `Qwen2.5-1.5B-Instruct` (Sprint 2 trauma-routed 8 cases + 3-case A/B baseline)
  2. `MedGemma-1.5-4B-IT` (Sprint 2 biomed-routed 7 cases + 3-case A/B baseline)

Usage:
    set -a && source .runtime/endpoint.env && set +a
    ORTHO_FAST_MODEL_ID="orthobio-qwen2.5-1.5b-instruct-q4_k_m" \
      uv run python -u evals/run_sprint3_ab_eval.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from evals.run_sprint2_eval import _evaluate_domain_checks, _summarize_runs
from ortho_agent.agent import run_case_assessment
from ortho_agent.audit import clear_dynamodb_audit_table, verify_dynamodb_audit_count

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_CASES_PATH = REPO_ROOT / "data" / "cases" / "sprint2_golden_cases.json"
SPRINT2_RESULTS_PATH = REPO_ROOT / "evals" / "sprint2_results.json"
OUTPUT_PATH = REPO_ROOT / "evals" / "sprint3_ab_results.json"


def compute_sprint2_vs_sprint3_deltas(
    sprint2_report: dict[str, Any],
    ft_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare fine-tuned 1.5B runs against Sprint 2 base 1.5B and MedGemma-4B baselines."""
    s2_cases = sprint2_report["routed_golden_15_cases"]
    s2_fast_ids = {
        r["case_id"] for r in s2_cases if r["routing"]["route_tier"] == "fast_1_5b"
    }
    s2_biomed_ids = {
        r["case_id"] for r in s2_cases if r["routing"]["route_tier"] == "biomed_4b"
    }
    ab3_ids = {
        r["case_id"] for r in sprint2_report["ab_model_comparison_3_cases"]["fast_1_5b_cases"]
    }

    s2_fast_subset = [r for r in s2_cases if r["case_id"] in s2_fast_ids]
    s2_biomed_subset = [r for r in s2_cases if r["case_id"] in s2_biomed_ids]

    ft_fast_subset = [r for r in ft_results if r["case_id"] in s2_fast_ids]
    ft_biomed_subset = [r for r in ft_results if r["case_id"] in s2_biomed_ids]
    ft_ab3_subset = [r for r in ft_results if r["case_id"] in ab3_ids]

    s2_fast_summary = _summarize_runs(s2_fast_subset)
    s2_biomed_summary = _summarize_runs(s2_biomed_subset)
    ft_fast_summary = _summarize_runs(ft_fast_subset)
    ft_biomed_summary = _summarize_runs(ft_biomed_subset)
    ft_ab3_summary = _summarize_runs(ft_ab3_subset)
    ft_all15_summary = _summarize_runs(ft_results)

    return {
        "all_15_finetuned_1_5b": ft_all15_summary,
        "trauma_8_cases_base_vs_finetuned": {
            "sprint2_base_1_5b": s2_fast_summary,
            "sprint3_finetuned_1_5b": ft_fast_summary,
            "keyword_recall_delta": round(
                ft_fast_summary["avg_keyword_recall"] - s2_fast_summary["avg_keyword_recall"],
                3,
            ),
            "latency_delta_sec": round(
                ft_fast_summary["avg_wall_latency_sec"] - s2_fast_summary["avg_wall_latency_sec"],
                3,
            ),
        },
        "biomed_7_cases_medgemma4b_vs_finetuned_1_5b": {
            "sprint2_medgemma_4b": s2_biomed_summary,
            "sprint3_finetuned_1_5b": ft_biomed_summary,
            "keyword_recall_gap_vs_4b": round(
                ft_biomed_summary["avg_keyword_recall"] - s2_biomed_summary["avg_keyword_recall"],
                3,
            ),
            "speedup_factor_vs_4b": round(
                s2_biomed_summary["avg_wall_latency_sec"]
                / max(ft_biomed_summary["avg_wall_latency_sec"], 0.001),
                2,
            ),
        },
        "ab_3_cases_finetuned_1_5b": ft_ab3_summary,
    }


def main() -> None:
    golden_cases = json.loads(GOLDEN_CASES_PATH.read_text(encoding="utf-8"))
    sprint2_report = json.loads(SPRINT2_RESULTS_PATH.read_text(encoding="utf-8"))

    fast_url = os.environ["ORTHO_LLM_BASE_URL"]
    model_id = os.environ.setdefault("ORTHO_FAST_MODEL_ID", "orthobio-qwen2.5-1.5b-instruct-q4_k_m")

    cleared = clear_dynamodb_audit_table()
    if cleared:
        print(f"Cleared {cleared} prior DynamoDB audit rows before Sprint 3 A/B benchmark.")

    print(
        f"=== Sprint 3 A/B Benchmark: Evaluating {model_id} on all 15 Golden Cases ==="
    )
    ft_results: list[dict[str, Any]] = []
    for idx, case in enumerate(golden_cases, start=1):
        print(f"[FT-1.5B {idx}/{len(golden_cases)}] Running {case['case_id']}: {case['title']}...")
        res = run_case_assessment(
            case,
            base_url=fast_url,
            force_route="fast_1_5b",
            persist_audit=True,
        )
        checks = _evaluate_domain_checks(case, res)
        res["eval_checks"] = checks
        ft_results.append(res)
        print(
            f"  -> raw_urg={checks['urgency_llm_raw']} -> final_urg={checks['urgency_final']} "
            f"(exp={checks['urgency_expected']}) | kw_recall={checks['keyword_recall']} | "
            f"lat={res['metrics']['wall_latency_sec']}s | tok/s={res['metrics']['predicted_per_second']}"
        )

    ddb_count = verify_dynamodb_audit_count()
    comparison = compute_sprint2_vs_sprint3_deltas(sprint2_report, ft_results)

    report = {
        "sprint": "sprint-3",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "infra": {
            "cloud": "aws-ephemeral-sandbox",
            "region": "us-east-1",
            "serving_topology": "m5.large (AVX-512 CPU, ghcr.io/ggml-org/llama.cpp:server)",
            "finetuned_model_id": model_id,
            "grounding_store": "aws-s3-private-encrypted-corpus",
            "audit_store": "aws-dynamodb-pay-per-request-redacted",
            "dynamodb_verified_audit_records": ddb_count,
        },
        "comparison": comparison,
        "finetuned_15_cases": ft_results,
    }

    OUTPUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    trauma_delta = comparison["trauma_8_cases_base_vs_finetuned"]["keyword_recall_delta"]
    speedup = comparison["biomed_7_cases_medgemma4b_vs_finetuned_1_5b"]["speedup_factor_vs_4b"]
    print(
        f"\nSaved Sprint 3 A/B report to {OUTPUT_PATH.relative_to(REPO_ROOT)} | "
        f"Trauma 8-case recall delta={trauma_delta:+.3f} | "
        f"Speedup vs MedGemma-4B={speedup}x | DynamoDB audits={ddb_count}"
    )


if __name__ == "__main__":
    main()
