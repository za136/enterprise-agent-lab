"""Sprint 2 unit tests: 15-case golden dataset, urgency guardrails, multi-model router, S3 RAG, and DynamoDB audit."""

from __future__ import annotations

from decimal import Decimal
import io
import json
from pathlib import Path
from typing import Any

from ortho_agent.audit import build_redacted_audit_record, write_audit_record_to_dynamodb
from ortho_agent.grounding import _S3_CARD_CACHE, load_grounding_cards_with_source
from ortho_agent.router import (
    calibrate_assessment_urgency,
    derive_deterministic_urgency,
    detect_emergent_red_flags,
    select_model_route,
)
from ortho_agent.schemas import OrthoBioAssessment
from ortho_agent.tools import TOOL_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sprint2_golden_15_cases_urgency_and_routing_balance() -> None:
    cases_path = REPO_ROOT / "data" / "cases" / "sprint2_golden_cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    assert len(cases) == 15

    fast_count = 0
    biomed_count = 0
    for case in cases:
        tool_fn = TOOL_REGISTRY[case["tool_name"]]
        tool_out = tool_fn(**case["tool_args"])
        det_urg, _, _ = derive_deterministic_urgency(case, tool_out)
        assert det_urg == case["expected_urgency"], (
            f"{case['case_id']} expected {case['expected_urgency']}, got {det_urg}"
        )

        route = select_model_route(
            case,
            tool_out,
            fast_base_url="http://127.0.0.1:8080/v1",
            biomed_base_url="http://127.0.0.2:8080/v1",
        )
        if route["route_tier"] == "biomed_4b":
            biomed_count += 1
        else:
            fast_count += 1

    assert fast_count == 8
    assert biomed_count == 7


def test_urgency_guardrail_overrides_false_emergent_and_preserves_true_red_flags() -> None:
    over_triaged = OrthoBioAssessment(
        case_id="CASE-BIO-003",
        anatomical_region="Femoral neck and distal radius",
        urgency_tier="emergent",
        red_flags_detected=[],
        primary_clinical_impression="High-turnover postmenopausal osteoporosis with secondary HPT.",
        bone_biology_mechanism="Vitamin D deficiency drives PTH elevation and osteoblast RANKL.",
        imaging_and_workup_plan=["Replete cholecalciferol", "Start antiresorptive therapy"],
        disclaimer="Synthetic educational case only; not clinical advice.",
    )
    calibrated, meta = calibrate_assessment_urgency(
        assessment=over_triaged,
        deterministic_tier="semi_urgent",
        emergent_flags=[],
        reason="Metabolic bone osteoporosis workup",
    )
    assert calibrated.urgency_tier == "semi_urgent"
    assert meta["llm_raw_urgency"] == "emergent"
    assert meta["was_calibrated"] is True

    flags = detect_emergent_red_flags(
        "Severe pain out of proportion with passive plantarflexion pain and tense compartment."
    )
    assert "acute_compartment_syndrome_signs" in flags


def test_router_graceful_fallback_when_biomed_endpoint_unset() -> None:
    case = {
        "case_id": "CASE-BIO-012",
        "topics": ["wnt_sclerostin"],
        "tool_name": "interpret_bone_turnover_panel",
    }
    route = select_model_route(
        case,
        {"bmd_category": "osteoporosis"},
        fast_base_url="http://127.0.0.1:8080/v1",
        biomed_base_url="",
    )
    assert route["route_tier"] == "fast_1_5b"
    assert route["base_url"] == "http://127.0.0.1:8080/v1"
    assert "fallback" in route["route_reason"]


def test_s3_grounding_loader_uses_mock_s3_client() -> None:
    _S3_CARD_CACHE.clear()

    class FakeS3Client:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
            self.calls.append((Bucket, Key))
            return {"Body": io.BytesIO(f"# Mock S3 Card for {Key}".encode("utf-8"))}

    fake_s3 = FakeS3Client()
    text, source = load_grounding_cards_with_source(
        topics=["wnt_sclerostin", "glucocorticoid_bone_loss"],
        s3_bucket="mock-ortho-bucket",
        s3_client=fake_s3,
    )
    assert source == "s3"
    assert "wnt_sclerostin_and_therapeutics.md" in text
    assert len(fake_s3.calls) == 1


def test_redacted_dynamodb_audit_record_strips_raw_prompt_and_converts_floats() -> None:
    secret_vignette = "UNIQUE_SYNTHETIC_PATIENT_VIGNETTE_STRING_DO_NOT_PERSIST"
    record = build_redacted_audit_record(
        case_id="CASE-BIO-003",
        user_prompt=f"Prompt wrapping {secret_vignette}",
        vignette=secret_vignette,
        route_info={
            "route_tier": "biomed_4b",
            "model_id": "medgemma-1.5-4b-it-q4_k_m",
            "route_reason": "Bone turnover panel",
        },
        grounding_source="s3",
        tool_name="interpret_bone_turnover_panel",
        tool_output={"ctx_to_p1np_ratio": 8.84},
        calibration_meta={"llm_raw_urgency": "emergent", "was_calibrated": True},
        assessment={"urgency_tier": "semi_urgent", "red_flags_detected": []},
        metrics={
            "wall_latency_sec": 42.125,
            "prompt_tokens": 920,
            "completion_tokens": 185,
            "predicted_per_second": 4.39,
        },
    )
    serialized = json.dumps(record)
    assert secret_vignette not in serialized
    assert record["prompt_redacted"] is True
    assert len(record["prompt_sha256"]) == 64

    class FakeDynamoTable:
        def __init__(self) -> None:
            self.items: list[dict[str, Any]] = []

        def put_item(self, *, Item: dict[str, Any]) -> None:
            self.items.append(Item)

    fake_table = FakeDynamoTable()
    audit_id = write_audit_record_to_dynamodb(record, ddb_table=fake_table)
    assert audit_id == record["audit_id"]
    stored = fake_table.items[0]
    assert isinstance(stored["wall_latency_sec"], Decimal)
    assert isinstance(stored["tool_output"]["ctx_to_p1np_ratio"], Decimal)
