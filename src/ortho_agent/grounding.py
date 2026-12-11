"""Markdown knowledge-card retrieval supporting both AWS S3 RAG corpus and local disk."""

from __future__ import annotations

import os
from pathlib import Path

import boto3

_DEFAULT_CARDS_DIR = Path(__file__).resolve().parents[2] / "data" / "knowledge_cards"

_TOPIC_TO_CARD: dict[str, str] = {
    "fracture_healing": "fracture_healing_and_red_flags.md",
    "compartment_syndrome": "fracture_healing_and_red_flags.md",
    "cauda_equina": "fracture_healing_and_red_flags.md",
    "open_fracture": "fracture_healing_and_red_flags.md",
    "ottawa_ankle": "pathologic_fractures_and_scoring.md",
    "mirels_score": "pathologic_fractures_and_scoring.md",
    "pathologic_fracture": "pathologic_fractures_and_scoring.md",
    "bone_remodeling": "bone_remodeling_biochemistry.md",
    "rank_rankl_opg": "bone_remodeling_biochemistry.md",
    "turnover_markers": "bone_remodeling_biochemistry.md",
    "wnt_sclerostin": "wnt_sclerostin_and_therapeutics.md",
    "glucocorticoid_bone_loss": "wnt_sclerostin_and_therapeutics.md",
    "bone_therapeutics": "wnt_sclerostin_and_therapeutics.md",
}

_S3_CARD_CACHE: dict[tuple[str, str], str] = {}


def _select_card_filenames(topics: list[str], cards_dir: Path) -> list[str]:
    selected: list[str] = []
    for topic in topics:
        filename = _TOPIC_TO_CARD.get(topic)
        if filename and filename not in selected:
            selected.append(filename)
    if not selected:
        selected = sorted(p.name for p in cards_dir.glob("*.md"))
    return selected


def _fetch_card_from_s3(bucket: str, filename: str, s3_client: object | None = None) -> str:
    cache_key = (bucket, filename)
    if cache_key in _S3_CARD_CACHE:
        return _S3_CARD_CACHE[cache_key]

    if s3_client is None:
        profile = os.environ.get("AWS_PROFILE")
        region = os.environ.get("AWS_REGION", "us-east-1")
        session = boto3.Session(profile_name=profile, region_name=region)
        client = session.client("s3")
    else:
        client = s3_client

    key = f"knowledge_cards/{filename}"
    resp = client.get_object(Bucket=bucket, Key=key)
    body = resp["Body"].read().decode("utf-8").strip()
    _S3_CARD_CACHE[cache_key] = body
    return body


def load_grounding_cards_with_source(
    topics: list[str],
    cards_dir: Path | None = None,
    s3_bucket: str | None = None,
    s3_client: object | None = None,
) -> tuple[str, str]:
    """Load deduplicated reference cards from S3 (if configured) with local fallback.

    Returns `(combined_markdown, grounding_source)` where `grounding_source` is
    `"s3"` or `"local"` (never embeds bucket IDs in evaluation artifacts).
    """
    root = cards_dir or _DEFAULT_CARDS_DIR
    selected_files = _select_card_filenames(topics, root)
    resolved_bucket = s3_bucket if s3_bucket is not None else os.environ.get("ORTHO_S3_CORPUS_BUCKET", "")

    if resolved_bucket:
        sections = [
            _fetch_card_from_s3(resolved_bucket, filename, s3_client=s3_client)
            for filename in selected_files
        ]
        return "\n\n---\n\n".join(sections), "s3"

    sections = []
    for filename in selected_files:
        card_path = root / filename
        if card_path.is_file():
            sections.append(card_path.read_text(encoding="utf-8").strip())
    return "\n\n---\n\n".join(sections), "local"


def load_grounding_cards(topics: list[str], cards_dir: Path | None = None) -> str:
    """Backwards-compatible wrapper returning combined grounding markdown."""
    text, _ = load_grounding_cards_with_source(topics=topics, cards_dir=cards_dir, s3_bucket="")
    return text
