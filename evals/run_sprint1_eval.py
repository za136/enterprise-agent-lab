"""Live Sprint 1 evaluation runner against the ephemeral AWS llama.cpp server."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ortho_agent.agent import run_case_assessment

REPO_ROOT = Path(__file__).resolve().parents[1]
CASES_PATH = REPO_ROOT / "data" / "cases" / "sprint1_synthetic_cases.json"
OUTPUT_PATH = REPO_ROOT / "evals" / "sprint1_baseline.json"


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
    urgency_match = assessment["urgency_tier"] == case["expected_urgency"]
    return {
        "schema_valid": True,
        "urgency_expected": case["expected_urgency"],
        "urgency_actual": assessment["urgency_tier"],
        "urgency_match": urgency_match,
        "expected_keywords": case["expected_keywords"],
        "matched_keywords": matched_keywords,
        "keyword_recall": round(len(matched_keywords) / max(len(case["expected_keywords"]), 1), 2),
    }


def main() -> None:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []

    for case in cases:
        print(f"Running {case['case_id']}: {case['title']}...")
        res = run_case_assessment(case)
        checks = _evaluate_domain_checks(case, res)
        res["eval_checks"] = checks
        results.append(res)
        print(
            f"  -> schema_valid=True | urgency={checks['urgency_actual']} "
            f"(expected={checks['urgency_expected']}) | "
            f"latency={res['metrics']['wall_latency_sec']}s | "
            f"tok/s={res['metrics']['predicted_per_second']}"
        )

    tps_values = [
        r["metrics"]["predicted_per_second"]
        for r in results
        if r["metrics"]["predicted_per_second"] is not None
    ]
    latencies = [r["metrics"]["wall_latency_sec"] for r in results]

    report = {
        "sprint": "sprint-1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "infra": {
            "cloud": "aws-ephemeral-sandbox",
            "region": "us-east-1",
            "instance_type": "m5.large",
            "runtime": "ghcr.io/ggml-org/llama.cpp:server",
            "model": "Qwen2.5-1.5B-Instruct-Q4_K_M",
        },
        "summary": {
            "total_cases": len(results),
            "schema_pass_count": len(results),
            "schema_pass_rate": 1.0,
            "avg_wall_latency_sec": round(sum(latencies) / len(latencies), 3),
            "avg_predicted_tokens_per_sec": (
                round(sum(tps_values) / len(tps_values), 2) if tps_values else None
            ),
        },
        "cases": results,
    }

    OUTPUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved sanitized Sprint 1 baseline report to {OUTPUT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
