"""Tests for M1 eval authoring model pin and equal-length documentation parity."""

from __future__ import annotations

import json
from pathlib import Path

from eval.verify_doc_parity import (
    DEFAULT_DOC_A,
    DEFAULT_DOC_B,
    DEFAULT_PREREG,
    check_doc_parity,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_eval_authoring_model_is_pinned_before_eval() -> None:
    prereg = json.loads(DEFAULT_PREREG.read_text(encoding="utf-8"))
    am = prereg["protocol"]["authoring_model"]
    assert am["primary_model"] == "claude-sonnet-4-20250514"
    assert am["primary_model"] != "pinned_before_m1_eval_start"


def test_equal_length_docs_within_5pct_words_and_tokens() -> None:
    report = check_doc_parity(DEFAULT_DOC_A, DEFAULT_DOC_B)
    assert report["passed"] is True
    assert report["checks"]["word_count_within_5pct"] is True
    assert report["checks"]["regex_token_count_within_5pct"] is True
    assert report["checks"]["bpe_token_count_within_5pct"] is True
    assert report["deltas"]["word_count_delta_pct"] <= 5.0
    assert report["deltas"]["regex_token_count_delta_pct"] <= 5.0
    if report["deltas"]["bpe_token_count_delta_pct"] is not None:
        assert report["deltas"]["bpe_token_count_delta_pct"] <= 5.0


def test_doc_parity_fails_when_docs_diverge(tmp_path: Path) -> None:
    a = tmp_path / "a.md"
    b = tmp_path / "b.md"
    a.write_text("word " * 100, encoding="utf-8")
    b.write_text("word " * 130, encoding="utf-8")
    report = check_doc_parity(a, b)
    assert report["passed"] is False
    assert report["checks"]["word_count_within_5pct"] is False
    assert report["checks"]["regex_token_count_within_5pct"] is False


def test_committed_m1_doc_parity_output_matches_pass() -> None:
    parity_json = REPO_ROOT / "results" / "m1" / "doc_parity.json"
    assert parity_json.exists()
    data = json.loads(parity_json.read_text(encoding="utf-8"))
    assert data["passed"] is True
