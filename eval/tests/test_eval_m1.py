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
    assert prereg["preregistration_version"] == "1.1"
    am = prereg["protocol"]["authoring_model"]
    assert am["primary_model"] == "claude-sonnet-5-5-medium"
    assert am["primary_model"] != "pinned_before_m1_eval_start"
    assert am["runner"] == "agy headless"
    assert am["same_model_both_arms"] is True
    assert am["authoring_mode"] == "agentic via agy"
    assert am["allowed_tools"] == ["compile", "run"]
    assert am["same_tools_both_arms"] is True
    assert am["amendment_reason"] == "no paid API key"
    assert am["amended_date"] == "2027-01-01"
    assert "agy" in am["token_and_attempt_logging"]
    assert "tokens" in am["token_and_attempt_logging"]
    assert "attempts" in am["token_and_attempt_logging"]


def test_preregistration_amendment_metadata() -> None:
    prereg = json.loads(DEFAULT_PREREG.read_text(encoding="utf-8"))
    amendments = prereg["amendments"]
    assert isinstance(amendments, list)
    assert len(amendments) == 1
    entry = amendments[0]
    assert entry["version"] == "1.1"
    assert entry["previous_version"] == "1.0"
    assert entry["date"] == "2027-01-01"
    assert entry["reason"] == "no paid API key"
    changes = entry["changes"]
    assert changes["primary_model_from"] == "claude-sonnet-4-20250514"
    assert changes["primary_model_to"] == "claude-sonnet-5-5-medium"
    assert changes["runner"] == "agy headless"
    assert changes["same_model_both_arms"] is True
    assert changes["authoring_mode"] == "agentic via agy"
    assert changes["allowed_tools"] == ["compile", "run"]
    assert changes["same_tools_both_arms"] is True
    assert "agy" in changes["logging"]
    assert "tokens" in changes["logging"]
    assert "attempts" in changes["logging"]


def test_preregistration_task_set_metrics_and_budget_unchanged() -> None:
    prereg = json.loads(DEFAULT_PREREG.read_text(encoding="utf-8"))
    expected_tasks = [
        ("T01", "vec_add"),
        ("T02", "fused_silu_mul"),
        ("T03", "gelu_tanh_approx"),
        ("T04", "row_sum"),
        ("T05", "row_max"),
        ("T06", "row_l2_norm"),
        ("T07", "softmax_last_axis"),
        ("T08", "masked_causal_softmax"),
        ("T09", "rmsnorm"),
        ("T10", "layernorm"),
        ("T11", "fused_residual_rmsnorm"),
        ("T12", "rope_neox"),
        ("T13", "rope_interleaved"),
        ("T14", "q4_group_dequant"),
        ("T15", "q4_group_matvec"),
        ("T16", "flash_attn_decode_gqa"),
        ("T17", "flash_attn_prefill_causal"),
        ("T18", "gemm_fp16_nt"),
        ("T19", "gemm_fp32_nn"),
        ("T20", "moe_topk_gather_weighted"),
    ]
    actual_tasks = [(t["id"], t["name"]) for t in prereg["tasks"]]
    assert actual_tasks == expected_tasks

    budget = prereg["protocol"]["attempt_budget"]
    assert budget == {
        "max_attempts": 3,
        "attempt_1": "zero_shot",
        "attempt_2": "diagnostic_repair_1",
        "attempt_3": "diagnostic_repair_2",
    }

    metrics = prereg["protocol"]["metrics"]
    assert metrics["pass_at_k"] == ["pass@1", "pass@3"]
    assert metrics["pass_stages"] == ["compile", "correctness", "perf"]
    assert metrics["token_counts"] == ["input_tokens", "output_tokens", "total_tokens"]
    assert "iterations_to_pass" in metrics
    assert "perf_measurement" in metrics

    parity = prereg["protocol"]["equal_length_doc_protocol"]
    assert parity["arms"] == ["kernel_lang", "mlx_metal_kernel_raw_msl"]
    assert parity["max_word_count_delta_pct"] == 5.0
    assert parity["max_token_count_delta_pct"] == 5.0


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
