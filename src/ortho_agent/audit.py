"""PHI- and prompt-redacted DynamoDB inference audit persistence for Sprint 2."""

from __future__ import annotations

import hashlib
import os
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

import boto3


def _to_dynamodb_safe(value: Any) -> Any:
    """Recursively convert floats to Decimal for boto3 DynamoDB serialization."""
    if isinstance(value, float):
        return Decimal(str(round(value, 4)))
    if isinstance(value, dict):
        return {k: _to_dynamodb_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_dynamodb_safe(v) for v in value]
    return value


def build_redacted_audit_record(
    *,
    case_id: str,
    user_prompt: str,
    vignette: str,
    route_info: dict[str, str],
    grounding_source: str,
    tool_name: str,
    tool_output: dict[str, Any],
    calibration_meta: dict[str, Any],
    assessment: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Create a structured audit item with SHA-256 prompt hashing (zero raw prompt/PHI storage)."""
    prompt_sha256 = hashlib.sha256(user_prompt.encode("utf-8")).hexdigest()
    return {
        "audit_id": str(uuid.uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "case_id": case_id,
        "prompt_redacted": True,
        "prompt_sha256": prompt_sha256,
        "vignette_char_length": len(vignette),
        "route_tier": route_info["route_tier"],
        "model_id": route_info["model_id"],
        "route_reason": route_info["route_reason"],
        "grounding_source": grounding_source,
        "tool_name": tool_name,
        "tool_output": tool_output,
        "llm_raw_urgency": calibration_meta["llm_raw_urgency"],
        "final_urgency_tier": assessment["urgency_tier"],
        "urgency_calibrated": calibration_meta["was_calibrated"],
        "red_flags_count": len(assessment.get("red_flags_detected", [])),
        "schema_valid": True,
        "wall_latency_sec": metrics.get("wall_latency_sec"),
        "prompt_tokens": metrics.get("prompt_tokens"),
        "completion_tokens": metrics.get("completion_tokens"),
        "predicted_per_second": metrics.get("predicted_per_second"),
    }


def write_audit_record_to_dynamodb(
    record: dict[str, Any],
    table_name: str | None = None,
    ddb_table: Any | None = None,
) -> str:
    """Persist a redacted audit record to AWS DynamoDB and return its `audit_id`."""
    if ddb_table is None:
        resolved_table = table_name or os.environ.get("ORTHO_DDB_AUDIT_TABLE", "")
        if not resolved_table:
            raise ValueError("ORTHO_DDB_AUDIT_TABLE must be provided to persist audit logs.")
        profile = os.environ.get("AWS_PROFILE")
        region = os.environ.get("AWS_REGION", "us-east-1")
        session = boto3.Session(profile_name=profile, region_name=region)
        table = session.resource("dynamodb").Table(resolved_table)
    else:
        table = ddb_table

    safe_item = _to_dynamodb_safe(record)
    table.put_item(Item=safe_item)
    return str(record["audit_id"])


def verify_dynamodb_audit_count(table_name: str | None = None) -> int:
    """Scan item count in the ephemeral DynamoDB audit table for post-eval verification."""
    resolved_table = table_name or os.environ.get("ORTHO_DDB_AUDIT_TABLE", "")
    if not resolved_table:
        return 0
    profile = os.environ.get("AWS_PROFILE")
    region = os.environ.get("AWS_REGION", "us-east-1")
    session = boto3.Session(profile_name=profile, region_name=region)
    table = session.resource("dynamodb").Table(resolved_table)
    resp = table.scan(Select="COUNT")
    return int(resp.get("Count", 0))


def clear_dynamodb_audit_table(table_name: str | None = None) -> int:
    """Remove prior partial run items so benchmark audit counts reflect a clean evaluation pass."""
    resolved_table = table_name or os.environ.get("ORTHO_DDB_AUDIT_TABLE", "")
    if not resolved_table:
        return 0
    profile = os.environ.get("AWS_PROFILE")
    region = os.environ.get("AWS_REGION", "us-east-1")
    session = boto3.Session(profile_name=profile, region_name=region)
    table = session.resource("dynamodb").Table(resolved_table)
    resp = table.scan(ProjectionExpression="audit_id")
    items = resp.get("Items", [])
    with table.batch_writer() as batch:
        for item in items:
            batch.delete_item(Key={"audit_id": item["audit_id"]})
    return len(items)
