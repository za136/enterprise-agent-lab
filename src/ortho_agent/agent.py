"""OrthoBio neuro-symbolic agent runner calling llama.cpp OpenAI-compatible API."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from ortho_agent.grounding import load_grounding_cards
from ortho_agent.schemas import OrthoBioAssessment, build_llama_json_schema
from ortho_agent.tools import TOOL_REGISTRY

_SYSTEM_PROMPT = (
    "You are an expert Musculoskeletal Orthopedics and Bone Biology/Biochemistry AI assistant "
    "evaluating synthetic educational cases. You MUST rely strictly on the provided deterministic "
    "tool calculation results and grounded clinical/biochemical reference cards. "
    "Escalate urgency_tier to 'emergent' whenever acute compartment syndrome, cauda equina, "
    "or open fracture signs appear. Return strictly valid JSON matching the requested schema."
)


def run_case_assessment(
    case: dict[str, Any],
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    """Execute deterministic tool + grounding + llama-server structured JSON synthesis."""
    resolved_url = (base_url or os.environ.get("ORTHO_LLM_BASE_URL", "")).rstrip("/")
    resolved_key = api_key or os.environ.get("ORTHO_LLM_API_KEY", "")
    if not resolved_url or not resolved_key:
        raise ValueError("ORTHO_LLM_BASE_URL and ORTHO_LLM_API_KEY must be set.")

    tool_name = case["tool_name"]
    if tool_name not in TOOL_REGISTRY:
        raise KeyError(f"Unknown deterministic tool: {tool_name}")

    tool_output = TOOL_REGISTRY[tool_name](**case["tool_args"])
    grounding_text = load_grounding_cards(case.get("topics", []))

    user_prompt = (
        f"Case ID: {case['case_id']}\n"
        f"Vignette:\n{case['vignette']}\n\n"
        f"Deterministic Tool Output ({tool_name}):\n{json.dumps(tool_output, indent=2)}\n\n"
        f"Grounded Reference Knowledge:\n{grounding_text}\n\n"
        "Synthesize an accurate OrthoBioAssessment JSON. Include the exact case_id, detect any "
        "orthopedic red flags, summarize the clinical impression, explain the bone biology / "
        "biochemistry mechanism clearly, list concrete imaging/workup steps, and include an "
        "educational synthetic-data disclaimer."
    )

    payload = {
        "model": "qwen2.5-1.5b-instruct-q4_k_m",
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 700,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "OrthoBioAssessment",
                "strict": True,
                "schema": build_llama_json_schema(),
            },
        },
    }

    t0 = time.perf_counter()
    with httpx.Client(timeout=timeout_seconds) as client:
        resp = client.post(
            f"{resolved_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {resolved_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        resp.raise_for_status()
        raw_body = resp.json()
    wall_latency_sec = round(time.perf_counter() - t0, 3)

    content = raw_body["choices"][0]["message"]["content"]
    assessment = OrthoBioAssessment.model_validate_json(content)

    timings = raw_body.get("timings", {})
    usage = raw_body.get("usage", {})
    return {
        "case_id": case["case_id"],
        "tool_name": tool_name,
        "tool_output": tool_output,
        "assessment": assessment.model_dump(),
        "metrics": {
            "wall_latency_sec": wall_latency_sec,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "prompt_per_second": round(timings.get("prompt_per_second", 0.0), 2)
            if "prompt_per_second" in timings
            else None,
            "predicted_per_second": round(timings.get("predicted_per_second", 0.0), 2)
            if "predicted_per_second" in timings
            else None,
        },
    }
