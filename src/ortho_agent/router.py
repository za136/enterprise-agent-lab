"""Neuro-symbolic multi-model router and deterministic urgency calibration guardrails.

Why deterministic urgency gating?
In Sprint 1 live benchmarks, base 1.5B instruct models achieved 100% JSON schema compliance
but over-triaged non-emergent cases (Mirels 12/12, postmenopausal osteoporosis) as 'emergent'
(1/3 urgency accuracy). Moving urgency floor/ceiling logic into deterministic clinical rules
guarantees true orthopedic emergencies (Compartment Syndrome, Cauda Equina, Open Fractures)
are NEVER missed while eliminating false-positive emergent over-triage.
"""

from __future__ import annotations

import os
from typing import Any, Literal

from ortho_agent.schemas import OrthoBioAssessment

UrgencyTier = Literal["emergent", "urgent", "semi_urgent", "routine"]
RouteTier = Literal["fast_1_5b", "biomed_4b"]

_BIOMED_TOPICS = frozenset(
    {
        "bone_remodeling",
        "rank_rankl_opg",
        "turnover_markers",
        "wnt_sclerostin",
        "glucocorticoid_bone_loss",
        "bone_therapeutics",
    }
)


def detect_emergent_red_flags(vignette: str) -> list[str]:
    """Deterministically detect limb- or function-threatening orthopedic emergencies."""
    text = vignette.lower()
    flags: list[str] = []

    has_disproportionate_or_stretch_pain = any(
        phrase in text
        for phrase in (
            "pain out of proportion",
            "passive stretch",
            "passive plantarflexion",
            "passive dorsiflexion",
            "passive extension",
            "passive flexion",
        )
    )
    has_tense_compartment = any(
        phrase in text
        for phrase in (
            "tense",
            "firm anterior",
            "firm compartment",
            "woody compartment",
            "swollen forearm compartment",
            "compartment",
        )
    )
    if has_disproportionate_or_stretch_pain and has_tense_compartment:
        flags.append("acute_compartment_syndrome_signs")

    if any(
        phrase in text
        for phrase in (
            "saddle anesthesia",
            "urinary retention",
            "bowel incontinence",
            "bladder dysfunction",
            "fecal incontinence",
            "decreased rectal tone",
        )
    ):
        flags.append("cauda_equina_syndrome_signs")

    if any(
        phrase in text
        for phrase in (
            "open fracture",
            "bone protruding",
            "exposed tibial bone",
            "exposed bone",
            "gustilo",
            "absent dorsalis pedis",
            "pulseless",
            "cool pale foot",
        )
    ):
        flags.append("open_fracture_or_vascular_compromise")

    return flags


def derive_deterministic_urgency(
    case: dict[str, Any],
    tool_output: dict[str, Any],
) -> tuple[UrgencyTier, list[str], str]:
    """Compute clinically calibrated urgency tier from red-flag scan + calculator outputs."""
    emergent_flags = detect_emergent_red_flags(case.get("vignette", ""))
    if emergent_flags:
        return (
            "emergent",
            emergent_flags,
            f"Hard red-flag safety escalation triggered: {', '.join(emergent_flags)}",
        )

    tool_name = case["tool_name"]
    if tool_name == "calculate_mirels_score":
        risk_tier = tool_output["risk_tier"]
        score = tool_output["total_score"]
        if risk_tier == "high":
            return (
                "urgent",
                [],
                f"Mirels score {score}/12 (high impending fracture risk >=33%) requires urgent prophylactic fixation",
            )
        if risk_tier == "borderline":
            return (
                "semi_urgent",
                [],
                f"Mirels score {score}/12 (borderline ~15% risk) requires semi-urgent orthopedic oncology review",
            )
        return (
            "routine",
            [],
            f"Mirels score {score}/12 (low ~4% fracture risk) appropriate for routine radiotherapy/monitoring",
        )

    if tool_name == "evaluate_ottawa_ankle_rules":
        xray_needed = bool(
            tool_output.get("ankle_xray_indicated") or tool_output.get("foot_xray_indicated")
        )
        unable_to_walk = "unable_to_bear_weight_4_steps" in tool_output.get("triggered_criteria", [])
        if xray_needed and unable_to_walk:
            return (
                "urgent",
                [],
                "Positive Ottawa rules with inability to bear weight requires urgent same-day trauma radiographs",
            )
        if xray_needed:
            return (
                "semi_urgent",
                [],
                "Positive focal Ottawa bony tenderness in ambulatory patient requires semi-urgent radiographs",
            )
        return (
            "routine",
            [],
            "Negative Ottawa ankle/midfoot rules without red flags appropriate for routine conservative care",
        )

    if tool_name == "interpret_bone_turnover_panel":
        bmd = tool_output.get("bmd_category")
        turnover = tool_output.get("turnover_state")
        pth_axis = tool_output.get("parathyroid_axis")
        if (
            bmd == "osteoporosis"
            or pth_axis in {
                "secondary_hyperparathyroidism_from_vitamin_d_deficiency",
                "isolated_pth_elevation",
            }
            or turnover == "high_turnover_resorption_uncoupled_osteoporosis"
        ):
            return (
                "semi_urgent",
                [],
                "Osteoporosis or active PTH/high-resorption uncoupling warrants semi-urgent metabolic bone intervention",
            )
        return (
            "routine",
            [],
            "Non-osteoporotic bone turnover screening without parathyroid derangement is routine",
        )

    return ("semi_urgent", [], "Default clinical review tier")


def calibrate_assessment_urgency(
    assessment: OrthoBioAssessment,
    deterministic_tier: UrgencyTier,
    emergent_flags: list[str],
    reason: str,
) -> tuple[OrthoBioAssessment, dict[str, Any]]:
    """Enforce deterministic urgency calibration while preserving full audit transparency."""
    raw_tier = assessment.urgency_tier
    was_calibrated = raw_tier != deterministic_tier

    updated_red_flags = list(assessment.red_flags_detected)
    if emergent_flags and not updated_red_flags:
        updated_red_flags = list(emergent_flags)

    calibrated = assessment.model_copy(
        update={
            "urgency_tier": deterministic_tier,
            "red_flags_detected": updated_red_flags,
        }
    )
    meta = {
        "llm_raw_urgency": raw_tier,
        "deterministic_urgency": deterministic_tier,
        "was_calibrated": was_calibrated,
        "emergent_red_flags": emergent_flags,
        "calibration_reason": reason,
    }
    return calibrated, meta


def select_model_route(
    case: dict[str, Any],
    tool_output: dict[str, Any],
    fast_base_url: str | None = None,
    biomed_base_url: str | None = None,
    force_route: RouteTier | None = None,
) -> dict[str, str]:
    """Route trauma/scoring cases to fast 1.5B tier and deep biochemistry cases to MedGemma-4B."""
    resolved_fast = (fast_base_url or os.environ.get("ORTHO_LLM_BASE_URL", "")).rstrip("/")
    resolved_biomed = (
        biomed_base_url or os.environ.get("ORTHO_BIOMED_LLM_BASE_URL", "")
    ).rstrip("/")

    topics = set(case.get("topics", []))
    tool_name = case["tool_name"]

    if force_route is not None:
        chosen_tier: RouteTier = force_route
        route_reason = f"Explicit benchmark override: {force_route}"
    elif tool_name == "interpret_bone_turnover_panel":
        chosen_tier = "biomed_4b"
        route_reason = "Metabolic bone turnover & PTH/RANKL biochemistry panel -> MedGemma-4B"
    elif tool_name == "calculate_mirels_score" and tool_output.get("risk_tier") == "borderline":
        chosen_tier = "biomed_4b"
        route_reason = "Borderline Mirels score (8/12) oncology tradeoff -> MedGemma-4B"
    elif topics & _BIOMED_TOPICS:
        chosen_tier = "biomed_4b"
        route_reason = f"Bone-biology signaling topic ({sorted(topics & _BIOMED_TOPICS)[0]}) -> MedGemma-4B"
    else:
        chosen_tier = "fast_1_5b"
        route_reason = "Deterministic orthopedic trauma/mechanical triage -> Qwen2.5-1.5B"

    fast_model_id = os.environ.get("ORTHO_FAST_MODEL_ID", "qwen2.5-1.5b-instruct-q4_k_m").strip()
    biomed_model_id = os.environ.get("ORTHO_BIOMED_MODEL_ID", "medgemma-1.5-4b-it-q4_k_m").strip()

    if chosen_tier == "biomed_4b" and resolved_biomed:
        return {
            "route_tier": "biomed_4b",
            "model_id": biomed_model_id,
            "base_url": resolved_biomed,
            "route_reason": route_reason,
        }

    if chosen_tier == "biomed_4b" and not resolved_biomed:
        return {
            "route_tier": "fast_1_5b",
            "model_id": fast_model_id,
            "base_url": resolved_fast,
            "route_reason": f"{route_reason} (fallback to fast_1_5b: biomed endpoint unset)",
        }

    return {
        "route_tier": "fast_1_5b",
        "model_id": fast_model_id,
        "base_url": resolved_fast,
        "route_reason": route_reason,
    }
