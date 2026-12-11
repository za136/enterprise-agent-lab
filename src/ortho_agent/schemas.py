"""Flat Pydantic schema and GBNF-safe JSON Schema builder for OrthoBio outputs.

Keeping the schema completely flat (no nested $defs or Optional union types) ensures
llama.cpp's JSON-schema-to-GBNF grammar compiler enforces valid JSON deterministically.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class OrthoBioAssessment(BaseModel):
    """Structured clinical and bone-biology assessment returned by the OrthoBio agent."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    anatomical_region: str = Field(min_length=2)
    urgency_tier: Literal["emergent", "urgent", "semi_urgent", "routine"]
    red_flags_detected: list[str]
    primary_clinical_impression: str = Field(min_length=10)
    bone_biology_mechanism: str = Field(min_length=10)
    imaging_and_workup_plan: list[str] = Field(min_length=1)
    disclaimer: str = Field(min_length=10)


def build_llama_json_schema() -> dict[str, Any]:
    """Return a flat, strict JSON Schema compatible with llama-server json_schema mode."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "case_id",
            "anatomical_region",
            "urgency_tier",
            "red_flags_detected",
            "primary_clinical_impression",
            "bone_biology_mechanism",
            "imaging_and_workup_plan",
            "disclaimer",
        ],
        "properties": {
            "case_id": {"type": "string"},
            "anatomical_region": {"type": "string"},
            "urgency_tier": {
                "type": "string",
                "enum": ["emergent", "urgent", "semi_urgent", "routine"],
            },
            "red_flags_detected": {
                "type": "array",
                "maxItems": 4,
                "items": {"type": "string"},
            },
            "primary_clinical_impression": {"type": "string"},
            "bone_biology_mechanism": {"type": "string"},
            "imaging_and_workup_plan": {
                "type": "array",
                "minItems": 1,
                "maxItems": 4,
                "items": {"type": "string"},
            },
            "disclaimer": {"type": "string"},
        },
    }
