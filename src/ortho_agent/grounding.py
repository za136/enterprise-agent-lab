"""Lightweight markdown knowledge-card retrieval for Sprint 1 grounding."""

from __future__ import annotations

from pathlib import Path

_DEFAULT_CARDS_DIR = Path(__file__).resolve().parents[2] / "data" / "knowledge_cards"

_TOPIC_TO_CARD: dict[str, str] = {
    "fracture_healing": "fracture_healing_and_red_flags.md",
    "compartment_syndrome": "fracture_healing_and_red_flags.md",
    "ottawa_ankle": "pathologic_fractures_and_scoring.md",
    "mirels_score": "pathologic_fractures_and_scoring.md",
    "pathologic_fracture": "pathologic_fractures_and_scoring.md",
    "bone_remodeling": "bone_remodeling_biochemistry.md",
    "rank_rankl_opg": "bone_remodeling_biochemistry.md",
    "turnover_markers": "bone_remodeling_biochemistry.md",
}


def load_grounding_cards(topics: list[str], cards_dir: Path | None = None) -> str:
    """Load and deduplicate markdown knowledge cards relevant to the case topics."""
    root = cards_dir or _DEFAULT_CARDS_DIR
    selected_files: list[str] = []
    for topic in topics:
        filename = _TOPIC_TO_CARD.get(topic)
        if filename and filename not in selected_files:
            selected_files.append(filename)

    if not selected_files:
        selected_files = sorted(p.name for p in root.glob("*.md"))

    sections: list[str] = []
    for filename in selected_files:
        card_path = root / filename
        if card_path.is_file():
            sections.append(card_path.read_text(encoding="utf-8").strip())
    return "\n\n---\n\n".join(sections)
