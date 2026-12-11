"""Unit tests for Sprint 3 SFT dataset integrity, leakage guards, notebook hygiene, and A/B eval."""

from __future__ import annotations

import json
from pathlib import Path
import re

from evals.run_sprint3_ab_eval import compute_sprint2_vs_sprint3_deltas
from ortho_agent.agent import _SYSTEM_PROMPT
from ortho_agent.router import select_model_route
from ortho_agent.schemas import OrthoBioAssessment
from training.build_sft_dataset import (
    GOLDEN_CASES_PATH,
    TRAIN_PATH,
    VAL_PATH,
    build_sft_records,
    jaccard_similarity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "training" / "OrthoBio_Sprint3_QLoRA_T4.ipynb"
SPRINT2_RESULTS_PATH = REPO_ROOT / "evals" / "sprint2_results.json"


def test_sft_jsonl_files_exist_and_validate_pydantic() -> None:
    assert TRAIN_PATH.is_file(), "Run training/build_sft_dataset.py to generate train JSONL"
    assert VAL_PATH.is_file(), "Run training/build_sft_dataset.py to generate val JSONL"

    train_rows = [json.loads(line) for line in TRAIN_PATH.read_text(encoding="utf-8").splitlines()]
    val_rows = [json.loads(line) for line in VAL_PATH.read_text(encoding="utf-8").splitlines()]
    assert len(train_rows) >= 30
    assert len(val_rows) >= 6

    all_ids: set[str] = set()
    for row in train_rows + val_rows:
        assert row["case_id"] not in all_ids
        all_ids.add(row["case_id"])
        msgs = row["messages"]
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        assert msgs[0]["content"] == _SYSTEM_PROMPT
        parsed = OrthoBioAssessment.model_validate_json(msgs[2]["content"])
        assert parsed.case_id == row["case_id"]
        assert parsed.urgency_tier == row["urgency_tier"]
        assert len(parsed.red_flags_detected) <= 4
        assert 1 <= len(parsed.imaging_and_workup_plan) <= 4


def test_zero_train_eval_data_leakage() -> None:
    golden_cases = json.loads(GOLDEN_CASES_PATH.read_text(encoding="utf-8"))
    golden_ids = {c["case_id"] for c in golden_cases}
    golden_vignettes = [c["vignette"] for c in golden_cases]

    train_records, val_records, max_sim = build_sft_records()
    assert max_sim < 0.45
    for rec in train_records + val_records:
        assert rec["case_id"] not in golden_ids
        user_msg = rec["messages"][1]["content"]
        vignette_block = user_msg.split("Vignette:\n", 1)[1].split("\n\nDeterministic Tool Output", 1)[0]
        for gv in golden_vignettes:
            assert jaccard_similarity(vignette_block, gv) < 0.45


def test_colab_notebook_valid_nbformat_and_secret_free() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
    raw_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", raw_text), (
        "Notebook must never embed a literal Hugging Face token"
    )
    assert "AKIA" not in raw_text, "Notebook must never embed AWS access keys"


def test_fast_model_id_env_override(monkeypatch) -> None:
    monkeypatch.setenv("ORTHO_FAST_MODEL_ID", "orthobio-qwen2.5-1.5b-instruct-q4_k_m")
    route = select_model_route(
        case={"tool_name": "evaluate_ottawa_ankle_rules", "topics": ["ottawa_ankle"]},
        tool_output={"ankle_xray_indicated": False, "foot_xray_indicated": False},
        fast_base_url="http://127.0.0.1:8080/v1",
        biomed_base_url="http://127.0.0.1:8081/v1",
    )
    assert route["route_tier"] == "fast_1_5b"
    assert route["model_id"] == "orthobio-qwen2.5-1.5b-instruct-q4_k_m"


def test_sprint3_delta_calculator_against_sprint2_results() -> None:
    s2 = json.loads(SPRINT2_RESULTS_PATH.read_text(encoding="utf-8"))
    # Smoke-test delta computation using Sprint 2's own 15 routed cases as a mock candidate
    deltas = compute_sprint2_vs_sprint3_deltas(s2, s2["routed_golden_15_cases"])
    assert deltas["trauma_8_cases_base_vs_finetuned"]["keyword_recall_delta"] == 0.0
    assert deltas["biomed_7_cases_medgemma4b_vs_finetuned_1_5b"]["speedup_factor_vs_4b"] == 1.0
