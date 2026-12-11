"""Live Sprint 2 evaluation runner:
1. 15-case Multi-Model Routed Golden Benchmark with S3 RAG corpus retrieval & DynamoDB redacted auditing.
2. Counterfactual cross-tier runs completing the 3-case Head-to-Head A/B benchmark
   (Qwen2.5-1.5B vs MedGemma-1.5-4B on m5.large) without duplicating already-computed 4B inferences.

Concurrency & horizontal scaling architecture:
- Fast 1.5B tier runs on 1 m5.large node (~8 tok/s).
- Biomed 4B tier distributes across N horizontal m5.large replicas (ORTHO_BIOMED_LLM_BASE_URLS, ~3.6 tok/s each).
- Strict 1-worker-per-EC2-instance pool ensures zero CPU thread oversubscription on any 2-vCPU node.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
from typing import Any

from ortho_agent.agent import run_case_assessment
from ortho_agent.audit import clear_dynamodb_audit_table, verify_dynamodb_audit_count
from ortho_agent.router import RouteTier, select_model_route
from ortho_agent.tools import TOOL_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[1]
SPRINT1_CASES_PATH = REPO_ROOT / "data" / "cases" / "sprint1_synthetic_cases.json"
SPRINT2_CASES_PATH = REPO_ROOT / "data" / "cases" / "sprint2_golden_cases.json"
OUTPUT_PATH = REPO_ROOT / "evals" / "sprint2_results.json"


def _resolve_biomed_urls() -> list[str]:
    csv_val = os.environ.get("ORTHO_BIOMED_LLM_BASE_URLS", "").strip()
    if csv_val:
        urls = [u.strip() for u in csv_val.split(",") if u.strip()]
        if urls:
            return urls
    single = os.environ.get("ORTHO_BIOMED_LLM_BASE_URL", "").strip()
    return [single] if single else []


def _evaluate_domain_checks(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    assessment = result["assessment"]
    combined_text = " ".join(
        [
            assessment["anatomical_region"],
            assessment["primary_clinical_impression"],
            assessment["bone_biology_mechanism"],
            " ".join(assessment["red_flags_detected"]),
            " ".join(assessment["imaging_and_workup_plan"]),
        ]
    ).lower()

    matched_keywords = [kw for kw in case["expected_keywords"] if kw.lower() in combined_text]
    raw_urgency = result["urgency_calibration"]["llm_raw_urgency"]
    final_urgency = assessment["urgency_tier"]
    return {
        "schema_valid": True,
        "urgency_expected": case["expected_urgency"],
        "urgency_llm_raw": raw_urgency,
        "urgency_raw_match": raw_urgency == case["expected_urgency"],
        "urgency_final": final_urgency,
        "urgency_final_match": final_urgency == case["expected_urgency"],
        "expected_keywords": case["expected_keywords"],
        "matched_keywords": matched_keywords,
        "keyword_recall": round(len(matched_keywords) / max(len(case["expected_keywords"]), 1), 2),
    }


def _summarize_runs(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    tps = [
        r["metrics"]["predicted_per_second"]
        for r in results
        if r["metrics"]["predicted_per_second"] is not None
    ]
    prefill = [
        r["metrics"]["prompt_per_second"]
        for r in results
        if r["metrics"]["prompt_per_second"] is not None
    ]
    latencies = [r["metrics"]["wall_latency_sec"] for r in results]
    raw_urg_matches = sum(1 for r in results if r["eval_checks"]["urgency_raw_match"])
    final_urg_matches = sum(1 for r in results if r["eval_checks"]["urgency_final_match"])
    avg_kw_recall = sum(r["eval_checks"]["keyword_recall"] for r in results) / max(total, 1)

    return {
        "total_cases": total,
        "schema_pass_count": total,
        "schema_pass_rate": 1.0,
        "raw_llm_urgency_accuracy": round(raw_urg_matches / max(total, 1), 3),
        "calibrated_urgency_accuracy": round(final_urg_matches / max(total, 1), 3),
        "avg_keyword_recall": round(avg_kw_recall, 3),
        "avg_wall_latency_sec": round(sum(latencies) / max(len(latencies), 1), 3),
        "avg_prompt_tokens_per_sec": round(sum(prefill) / len(prefill), 2) if prefill else None,
        "avg_predicted_tokens_per_sec": round(sum(tps) / len(tps), 2) if tps else None,
    }


def _run_pool_over_endpoints(
    pool_label: str,
    cases: list[dict[str, Any]],
    endpoint_urls: list[str],
    *,
    is_biomed: bool,
    force_route: RouteTier | None = None,
    persist_audit: bool = False,
) -> list[dict[str, Any]]:
    if not cases:
        return []

    work_q: queue.Queue[tuple[int, dict[str, Any]]] = queue.Queue()
    for idx, c in enumerate(cases, start=1):
        work_q.put((idx, c))

    def _worker(worker_idx: int, endpoint_url: str) -> list[dict[str, Any]]:
        worker_out: list[dict[str, Any]] = []
        tag = f"{pool_label}#r{worker_idx}"
        while True:
            try:
                idx, case = work_q.get_nowait()
            except queue.Empty:
                break
            print(f"[{tag} {idx}/{len(cases)}] Running {case['case_id']}: {case['title']}...")
            res = run_case_assessment(
                case,
                base_url=None if is_biomed else endpoint_url,
                biomed_base_url=endpoint_url if is_biomed else None,
                force_route=force_route,
                persist_audit=persist_audit,
            )
            checks = _evaluate_domain_checks(case, res)
            res["eval_checks"] = checks
            worker_out.append(res)
            print(
                f"  -> [{tag}] model={res['routing']['model_id']} | "
                f"raw_urg={checks['urgency_llm_raw']} -> final_urg={checks['urgency_final']} "
                f"(exp={checks['urgency_expected']}) | kw_recall={checks['keyword_recall']} | "
                f"lat={res['metrics']['wall_latency_sec']}s | tok/s={res['metrics']['predicted_per_second']}"
            )
        return worker_out

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(endpoint_urls)) as pool:
        futs = [
            pool.submit(_worker, w_idx, url)
            for w_idx, url in enumerate(endpoint_urls)
        ]
        for fut in futs:
            results.extend(fut.result())
    return results


def main() -> None:
    baseline_cases = json.loads(SPRINT1_CASES_PATH.read_text(encoding="utf-8"))
    golden_cases = json.loads(SPRINT2_CASES_PATH.read_text(encoding="utf-8"))

    fast_url = os.environ["ORTHO_LLM_BASE_URL"]
    biomed_urls = _resolve_biomed_urls()
    if not biomed_urls:
        raise ValueError("No biomedical endpoint URLs configured.")

    cleared = clear_dynamodb_audit_table()
    if cleared:
        print(f"Cleared {cleared} partial DynamoDB audit rows from prior interrupted run.")

    print(
        f"=== Phase 1: 15-Case Multi-Model Routed Golden Eval "
        f"(1x fast m5.large + {len(biomed_urls)}x biomed m5.large replicas) ==="
    )
    fast_queue: list[dict[str, Any]] = []
    biomed_queue: list[dict[str, Any]] = []
    for case in golden_cases:
        tool_out = TOOL_REGISTRY[case["tool_name"]](**case["tool_args"])
        route = select_model_route(case, tool_out)
        if route["route_tier"] == "biomed_4b":
            biomed_queue.append(case)
        else:
            fast_queue.append(case)

    print(
        f"Router split across 15 golden cases: fast_1_5b={len(fast_queue)} cases, "
        f"biomed_4b={len(biomed_queue)} cases."
    )

    with ThreadPoolExecutor(max_workers=2) as tier_pool:
        fut_routed_fast = tier_pool.submit(
            _run_pool_over_endpoints,
            "ROUTED-fast-1.5b",
            fast_queue,
            [fast_url],
            is_biomed=False,
            force_route=None,
            persist_audit=True,
        )
        fut_routed_biomed = tier_pool.submit(
            _run_pool_over_endpoints,
            "ROUTED-biomed-4b",
            biomed_queue,
            biomed_urls,
            is_biomed=True,
            force_route=None,
            persist_audit=True,
        )
        routed_combined = fut_routed_fast.result() + fut_routed_biomed.result()

    case_order = {c["case_id"]: i for i, c in enumerate(golden_cases)}
    routed_results = sorted(routed_combined, key=lambda r: case_order[r["case_id"]])
    routed_by_id = {r["case_id"]: r for r in routed_results}

    ddb_count = verify_dynamodb_audit_count()
    print(f"\nVerified DynamoDB redacted audit item count: {ddb_count} items.")

    print("\n=== Phase 2: Counterfactual Cross-Tier Runs for 3-Case A/B Comparison ===")
    cf_for_fast = [
        c for c in baseline_cases if routed_by_id[c["case_id"]]["routing"]["route_tier"] != "fast_1_5b"
    ]
    cf_for_biomed = [
        c for c in baseline_cases if routed_by_id[c["case_id"]]["routing"]["route_tier"] != "biomed_4b"
    ]

    with ThreadPoolExecutor(max_workers=2) as cf_pool:
        fut_cf_fast = cf_pool.submit(
            _run_pool_over_endpoints,
            "AB-cf-fast-1.5b",
            cf_for_fast,
            [fast_url],
            is_biomed=False,
            force_route="fast_1_5b",
            persist_audit=False,
        )
        fut_cf_biomed = cf_pool.submit(
            _run_pool_over_endpoints,
            "AB-cf-biomed-4b",
            cf_for_biomed,
            biomed_urls[:1],
            is_biomed=True,
            force_route="biomed_4b",
            persist_audit=False,
        )
        cf_fast_map = {r["case_id"]: r for r in fut_cf_fast.result()}
        cf_biomed_map = {r["case_id"]: r for r in fut_cf_biomed.result()}

    ab_fast_results = [
        routed_by_id[c["case_id"]]
        if routed_by_id[c["case_id"]]["routing"]["route_tier"] == "fast_1_5b"
        else cf_fast_map[c["case_id"]]
        for c in baseline_cases
    ]
    ab_biomed_results = [
        routed_by_id[c["case_id"]]
        if routed_by_id[c["case_id"]]["routing"]["route_tier"] == "biomed_4b"
        else cf_biomed_map[c["case_id"]]
        for c in baseline_cases
    ]

    report = {
        "sprint": "sprint-2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "infra": {
            "cloud": "aws-ephemeral-sandbox",
            "region": "us-east-1",
            "serving_topology": f"1x fast m5.large + {len(biomed_urls)}x biomed m5.large replicas (AVX-512 CPU, ghcr.io/ggml-org/llama.cpp:server)",
            "fast_tier_model": "Qwen2.5-1.5B-Instruct-Q4_K_M",
            "biomed_tier_model": "MedGemma-1.5-4B-IT-Q4_K_M",
            "grounding_store": "aws-s3-private-encrypted-corpus",
            "audit_store": "aws-dynamodb-pay-per-request-redacted",
            "dynamodb_verified_audit_records": ddb_count,
        },
        "ab_model_comparison_3_cases": {
            "fast_1_5b_summary": _summarize_runs(ab_fast_results),
            "biomed_4b_summary": _summarize_runs(ab_biomed_results),
            "fast_1_5b_cases": ab_fast_results,
            "biomed_4b_cases": ab_biomed_results,
        },
        "routed_golden_15_summary": {
            **_summarize_runs(routed_results),
            "fast_1_5b_routed_count": len(fast_queue),
            "biomed_4b_routed_count": len(biomed_queue),
            "s3_grounded_count": sum(
                1 for r in routed_results if r["routing"]["grounding_source"] == "s3"
            ),
            "dynamodb_persisted_count": sum(
                1 for r in routed_results if r["audit"]["persisted_to_dynamodb"]
            ),
        },
        "routed_golden_15_cases": routed_results,
    }

    OUTPUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved sanitized Sprint 2 benchmark report to {OUTPUT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
