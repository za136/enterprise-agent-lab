"""Deterministic orthopedic and bone-biochemistry clinical decision tools.

Why Python instead of LLM math? Small quantized models reliably synthesize context
when given exact numbers, whereas mental arithmetic on clinical cutoffs introduces
unacceptable hallucination risk.
"""

from __future__ import annotations

from typing import Any, Callable, Literal

_SITE_POINTS: dict[str, int] = {
    "upper_limb": 1,
    "lower_limb": 2,
    "peritrochanteric": 3,
}
_PAIN_POINTS: dict[str, int] = {
    "mild": 1,
    "moderate": 2,
    "functional": 3,
}
_LESION_POINTS: dict[str, int] = {
    "blastic": 1,
    "mixed": 2,
    "lytic": 3,
}
_SIZE_POINTS: dict[str, int] = {
    "under_one_third": 1,
    "one_to_two_thirds": 2,
    "over_two_thirds": 3,
}


def calculate_mirels_score(
    site: Literal["upper_limb", "lower_limb", "peritrochanteric"],
    pain: Literal["mild", "moderate", "functional"],
    lesion: Literal["blastic", "mixed", "lytic"],
    size_ratio: Literal["under_one_third", "one_to_two_thirds", "over_two_thirds"],
) -> dict[str, Any]:
    """Compute Mirels' classification score (4-12) for impending pathologic fracture."""
    breakdown = {
        "site": _SITE_POINTS[site],
        "pain": _PAIN_POINTS[pain],
        "lesion": _LESION_POINTS[lesion],
        "size_ratio": _SIZE_POINTS[size_ratio],
    }
    total = sum(breakdown.values())

    if total >= 9:
        risk_tier = "high"
        recommendation = (
            "High impending pathologic fracture risk (>=33%); prophylactic orthopedic "
            "internal fixation recommended prior to radiation therapy."
        )
    elif total == 8:
        risk_tier = "borderline"
        recommendation = (
            "Borderline impending fracture risk (~15%); prompt orthopedic oncology "
            "consultation to weigh prophylactic fixation vs radiotherapy."
        )
    else:
        risk_tier = "low"
        recommendation = (
            "Low impending fracture risk (~4%); conservative/radiotherapy management "
            "with protected weight-bearing monitoring."
        )

    return {
        "tool": "calculate_mirels_score",
        "total_score": total,
        "max_score": 12,
        "breakdown": breakdown,
        "risk_tier": risk_tier,
        "recommendation": recommendation,
    }


def evaluate_ottawa_ankle_rules(
    malleolar_zone_pain: bool,
    mid_foot_pain: bool,
    posterior_lateral_malleolus_tenderness: bool,
    posterior_medial_malleolus_tenderness: bool,
    base_fifth_metatarsal_tenderness: bool,
    navicular_tenderness: bool,
    unable_to_bear_weight_4_steps: bool,
) -> dict[str, Any]:
    """Evaluate Ottawa Ankle and Midfoot Rules for radiograph indication."""
    ankle_triggers: list[str] = []
    if malleolar_zone_pain:
        if posterior_lateral_malleolus_tenderness:
            ankle_triggers.append("posterior_lateral_malleolus_tenderness")
        if posterior_medial_malleolus_tenderness:
            ankle_triggers.append("posterior_medial_malleolus_tenderness")
        if unable_to_bear_weight_4_steps:
            ankle_triggers.append("unable_to_bear_weight_4_steps")

    foot_triggers: list[str] = []
    if mid_foot_pain:
        if base_fifth_metatarsal_tenderness:
            foot_triggers.append("base_fifth_metatarsal_tenderness")
        if navicular_tenderness:
            foot_triggers.append("navicular_tenderness")
        if unable_to_bear_weight_4_steps:
            foot_triggers.append("unable_to_bear_weight_4_steps")

    triggered_criteria = sorted(set(ankle_triggers + foot_triggers))
    return {
        "tool": "evaluate_ottawa_ankle_rules",
        "ankle_xray_indicated": bool(ankle_triggers),
        "foot_xray_indicated": bool(foot_triggers),
        "triggered_criteria": triggered_criteria,
        "note": (
            "Ottawa rules screen for fracture radiography only; acute neurovascular "
            "or compartment red flags override routine trauma triage immediately."
        ),
    }


def interpret_bone_turnover_panel(
    p1np_ng_ml: float,
    ctx_pg_ml: float,
    vit_d_25oh_ng_ml: float,
    pth_pg_ml: float,
    dexa_t_score: float,
) -> dict[str, Any]:
    """Classify metabolic bone remodeling balance, Vitamin D/PTH axis, and BMD."""
    findings: list[str] = []

    if dexa_t_score <= -2.5:
        bmd_category = "osteoporosis"
        findings.append(f"DEXA T-score {dexa_t_score:.1f} meets WHO osteoporosis threshold (<= -2.5)")
    elif dexa_t_score < -1.0:
        bmd_category = "osteopenia"
        findings.append(f"DEXA T-score {dexa_t_score:.1f} indicates low bone mass / osteopenia")
    else:
        bmd_category = "normal"

    # Reference thresholds for postmenopausal/adult metabolic screening
    high_resorption = ctx_pg_ml > 600.0
    elevated_formation = p1np_ng_ml > 75.0
    ctx_to_p1np_ratio = round(ctx_pg_ml / max(p1np_ng_ml, 1.0), 2)

    if high_resorption and bmd_category == "osteoporosis":
        turnover_state = "high_turnover_resorption_uncoupled_osteoporosis"
        findings.append(
            f"Elevated CTX ({ctx_pg_ml:.0f} pg/mL) with osteoporosis indicates accelerated "
            "osteoclast RANK/RANKL-mediated bone resorption exceeding osteoblast replacement"
        )
    elif high_resorption:
        turnover_state = "elevated_bone_resorption"
        findings.append(f"Elevated CTX ({ctx_pg_ml:.0f} pg/mL) suggests increased osteoclast activity")
    elif elevated_formation:
        turnover_state = "elevated_bone_formation"
        findings.append(f"Elevated P1NP ({p1np_ng_ml:.0f} ng/mL) reflects active osteoblast matrix synthesis")
    else:
        turnover_state = "balanced_or_low_turnover"

    if vit_d_25oh_ng_ml < 20.0 and pth_pg_ml > 65.0:
        parathyroid_axis = "secondary_hyperparathyroidism_from_vitamin_d_deficiency"
        findings.append(
            f"25-OH Vitamin D deficiency ({vit_d_25oh_ng_ml:.1f} ng/mL) driving elevated PTH "
            f"({pth_pg_ml:.1f} pg/mL), upregulating osteoblast RANKL and suppressing OPG"
        )
    elif vit_d_25oh_ng_ml < 20.0:
        parathyroid_axis = "vitamin_d_deficiency"
        findings.append(f"25-OH Vitamin D deficiency ({vit_d_25oh_ng_ml:.1f} ng/mL < 20 ng/mL)")
    elif pth_pg_ml > 65.0:
        parathyroid_axis = "isolated_pth_elevation"
        findings.append(f"Elevated PTH ({pth_pg_ml:.1f} pg/mL > 65 pg/mL); evaluate serum calcium")
    else:
        parathyroid_axis = "euparathyroid_vitamin_d_sufficient"

    return {
        "tool": "interpret_bone_turnover_panel",
        "bmd_category": bmd_category,
        "turnover_state": turnover_state,
        "parathyroid_axis": parathyroid_axis,
        "ctx_to_p1np_ratio": ctx_to_p1np_ratio,
        "findings": findings,
    }


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "calculate_mirels_score": calculate_mirels_score,
    "evaluate_ottawa_ankle_rules": evaluate_ottawa_ankle_rules,
    "interpret_bone_turnover_panel": interpret_bone_turnover_panel,
}
