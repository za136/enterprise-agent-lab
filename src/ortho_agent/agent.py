"""OrthoBio neuro-symbolic agent runner with S3 grounding, multi-model routing, and DynamoDB auditing."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from pydantic import ValidationError

from ortho_agent.audit import build_redacted_audit_record, write_audit_record_to_dynamodb
from ortho_agent.grounding import load_grounding_cards_with_source
from ortho_agent.router import (
    RouteTier,
    calibrate_assessment_urgency,
    derive_deterministic_urgency,
    select_model_route,
)
from ortho_agent.schemas import OrthoBioAssessment, build_llama_json_schema
from ortho_agent.tools import TOOL_REGISTRY

_SYSTEM_PROMPT = (
    "You are an expert Musculoskeletal Orthopedics and Bone Biology/Biochemistry AI assistant "
    "evaluating synthetic educational cases. Rely strictly on the deterministic tool calculation "
    "results and grounded clinical/biochemical reference cards. "
    "Assign urgency_tier accurately: use 'emergent' ONLY for acute compartment syndrome, cauda "
    "equina syndrome, open fractures, or vascular compromise; use 'urgent' for high Mirels (>=9) "
    "impending fractures or acute inability-to-walk trauma needing same-day imaging; use "
    "'semi_urgent' for osteoporosis/PTH metabolic bone workups, borderline Mirels (8), or "
    "ambulatory focal bony tenderness; use 'routine' for low-risk sprains or preventive panels. "
    "Keep explanations concise, precise, and strictly valid JSON matching the requested schema."
)


def run_case_assessment(
    case: dict[str, Any],
    base_url: str | None = None,
    biomed_base_url: str | None = None,
    api_key: str | None = None,
    force_route: RouteTier | None = None,
    s3_bucket: str | None = None,
    persist_audit: bool = False,
    audit_table_name: str | None = None,
    timeout_seconds: float = 420.0,
) -> dict[str, Any]:
    """Execute deterministic tool + S3/local grounding + routed LLM synthesis + urgency gate."""
    resolved_key = api_key or os.environ.get("ORTHO_LLM_API_KEY", "")
    tool_name = case["tool_name"]
    if tool_name not in TOOL_REGISTRY:
        raise KeyError(f"Unknown deterministic tool: {tool_name}")

    tool_output = TOOL_REGISTRY[tool_name](**case["tool_args"])
    det_urgency, emergent_flags, urgency_reason = derive_deterministic_urgency(case, tool_output)

    route_info = select_model_route(
        case=case,
        tool_output=tool_output,
        fast_base_url=base_url,
        biomed_base_url=biomed_base_url,
        force_route=force_route,
    )
    target_url = route_info["base_url"]
    if not target_url or not resolved_key:
        raise ValueError("ORTHO_LLM_BASE_URL and ORTHO_LLM_API_KEY must be set.")

    grounding_text, grounding_source = load_grounding_cards_with_source(
        topics=case.get("topics", []),
        s3_bucket=s3_bucket,
    )

    user_prompt = (
        f"Case ID: {case['case_id']}\n"
        f"Vignette:\n{case['vignette']}\n\n"
        f"Deterministic Tool Output ({tool_name}):\n{json.dumps(tool_output, indent=2)}\n\n"
        f"Deterministic Triage Guidance: Recommended urgency_tier='{det_urgency}' ({urgency_reason}).\n\n"
        f"Grounded Reference Knowledge:\n{grounding_text}\n\n"
        "Synthesize a concise, accurate OrthoBioAssessment JSON (1-2 crisp sentences per text "
        "field, 2-3 concrete workup items). Explicitly name the clinical score/rule used, key "
        "cellular/signaling actors (e.g., osteoclasts, osteoblasts, RANKL/OPG, Wnt/Sclerostin, "
        "PTH, CTX/P1NP), and specific orthopedic intervention (e.g., fasciotomy, prophylactic "
        "fixation, MRI/radiograph, radiotherapy) where applicable, plus a brief synthetic-data disclaimer."
    )

    schema = build_llama_json_schema()
    t0 = time.perf_counter()
    raw_assessment: OrthoBioAssessment | None = None
    raw_body: dict[str, Any] = {}

    for attempt, (temp, max_tok, rep_pen) in enumerate(
        ((0.1, 750, 1.12), (0.25, 900, 1.18)), start=1
    ):
        payload = {
            "model": route_info["model_id"],
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temp,
            "max_tokens": max_tok,
            "repeat_penalty": rep_pen,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "OrthoBioAssessment",
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        with httpx.Client(timeout=timeout_seconds) as client:
            resp = client.post(
                f"{target_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {resolved_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            raw_body = resp.json()

        content = raw_body["choices"][0]["message"]["content"]
        try:
            raw_assessment = OrthoBioAssessment.model_validate_json(content)
            break
        except ValidationError:
            if attempt == 2:
                raise

    assert raw_assessment is not None
    wall_latency_sec = round(time.perf_counter() - t0, 3)
    calibrated_assessment, calibration_meta = calibrate_assessment_urgency(
        assessment=raw_assessment,
        deterministic_tier=det_urgency,
        emergent_flags=emergent_flags,
        reason=urgency_reason,
    )

    timings = raw_body.get("timings", {})
    usage = raw_body.get("usage", {})
    metrics = {
        "wall_latency_sec": wall_latency_sec,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_per_second": round(timings.get("prompt_per_second", 0.0), 2)
        if "prompt_per_second" in timings
        else None,
        "predicted_per_second": round(timings.get("predicted_per_second", 0.0), 2)
        if "predicted_per_second" in timings
        else None,
    }

    assessment_dict = calibrated_assessment.model_dump()
    audit_record = build_redacted_audit_record(
        case_id=case["case_id"],
        user_prompt=user_prompt,
        vignette=case["vignette"],
        route_info=route_info,
        grounding_source=grounding_source,
        tool_name=tool_name,
        tool_output=tool_output,
        calibration_meta=calibration_meta,
        assessment=assessment_dict,
        metrics=metrics,
    )

    audit_persisted = False
    if persist_audit:
        write_audit_record_to_dynamodb(audit_record, table_name=audit_table_name)
        audit_persisted = True

    return {
        "case_id": case["case_id"],
        "tool_name": tool_name,
        "tool_output": tool_output,
        "routing": {
            "route_tier": route_info["route_tier"],
            "model_id": route_info["model_id"],
            "route_reason": route_info["route_reason"],
            "grounding_source": grounding_source,
        },
        "urgency_calibration": calibration_meta,
        "assessment": assessment_dict,
        "metrics": metrics,
        "audit": {
            "audit_id": audit_record["audit_id"],
            "prompt_sha256": audit_record["prompt_sha256"],
            "persisted_to_dynamodb": audit_persisted,
        },
    }
