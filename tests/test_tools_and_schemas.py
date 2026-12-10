"""Unit tests for deterministic orthopedic/biochemistry tools, grounding, and schemas."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from ortho_agent.grounding import load_grounding_cards
from ortho_agent.schemas import OrthoBioAssessment, build_llama_json_schema
from ortho_agent.tools import (
    calculate_mirels_score,
    evaluate_ottawa_ankle_rules,
    interpret_bone_turnover_panel,
)


def test_mirels_high_risk_peritrochanteric_lytic() -> None:
    res = calculate_mirels_score(
        site="peritrochanteric",
        pain="functional",
        lesion="lytic",
        size_ratio="over_two_thirds",
    )
    assert res["total_score"] == 12
    assert res["risk_tier"] == "high"
    assert "prophylactic" in res["recommendation"].lower()


def test_mirels_low_risk_upper_limb_blastic() -> None:
    res = calculate_mirels_score(
        site="upper_limb",
        pain="mild",
        lesion="blastic",
        size_ratio="under_one_third",
    )
    assert res["total_score"] == 4
    assert res["risk_tier"] == "low"


def test_ottawa_ankle_rules_triggers_ankle_only() -> None:
    res = evaluate_ottawa_ankle_rules(
        malleolar_zone_pain=True,
        mid_foot_pain=False,
        posterior_lateral_malleolus_tenderness=True,
        posterior_medial_malleolus_tenderness=False,
        base_fifth_metatarsal_tenderness=False,
        navicular_tenderness=False,
        unable_to_bear_weight_4_steps=True,
    )
    assert res["ankle_xray_indicated"] is True
    assert res["foot_xray_indicated"] is False
    assert "posterior_lateral_malleolus_tenderness" in res["triggered_criteria"]


def test_bone_turnover_panel_high_turnover_secondary_hpt() -> None:
    res = interpret_bone_turnover_panel(
        p1np_ng_ml=95.0,
        ctx_pg_ml=840.0,
        vit_d_25oh_ng_ml=14.0,
        pth_pg_ml=88.0,
        dexa_t_score=-3.1,
    )
    assert res["bmd_category"] == "osteoporosis"
    assert res["turnover_state"] == "high_turnover_resorption_uncoupled_osteoporosis"
    assert res["parathyroid_axis"] == "secondary_hyperparathyroidism_from_vitamin_d_deficiency"
    assert res["ctx_to_p1np_ratio"] == pytest.approx(8.84, abs=0.05)


def test_grounding_cards_load_and_deduplicate() -> None:
    text = load_grounding_cards(["fracture_healing", "compartment_syndrome", "rank_rankl_opg"])
    assert "Acute Compartment Syndrome" in text
    assert "RANKL" in text
    assert text.count("# Fracture Healing Stages") == 1


def test_flat_json_schema_and_pydantic_validation() -> None:
    schema = build_llama_json_schema()
    assert "$defs" not in json.dumps(schema)
    assert schema["additionalProperties"] is False

    sample = json.dumps(
        {
            "case_id": "CASE-TEST-001",
            "anatomical_region": "Proximal femur",
            "urgency_tier": "urgent",
            "red_flags_detected": ["Impending pathologic fracture"],
            "primary_clinical_impression": "High Mirels score peritrochanteric lytic lesion.",
            "bone_biology_mechanism": "Tumor-driven RANKL upregulation stimulates osteoclast resorption.",
            "imaging_and_workup_plan": ["Orthopedic oncology consult", "CT femur"],
            "disclaimer": "Educational synthetic case only; not medical advice.",
        }
    )
    parsed = OrthoBioAssessment.model_validate_json(sample)
    assert parsed.urgency_tier == "urgent"

    with pytest.raises(ValidationError):
        OrthoBioAssessment.model_validate({"case_id": "BAD"})


def test_sprint1_synthetic_cases_file_valid() -> None:
    cases_path = Path(__file__).resolve().parents[1] / "data" / "cases" / "sprint1_synthetic_cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    assert len(cases) == 3
    assert {c["case_id"] for c in cases} == {"CASE-ORTHO-001", "CASE-ORTHO-002", "CASE-BIO-003"}
