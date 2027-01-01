"""Unit tests for M5 per-step parity follow-up helpers (bf16 ULP, margins, markdown append)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from kernels.m5.run_m5_parity_steps import (
    BF16_MIN_SUBNORMAL,
    NATURAL_PROMPT_SHA256,
    SECTION_MARKER,
    append_parity_markdown,
    bf16_ulp,
    compare_step_logits,
    top2_metrics,
    verify_natural_prompt_source,
)


def test_bf16_ulp_normal_zero_subnormal_negative_and_nonfinite() -> None:
    # Exact powers of two & normal magnitudes
    assert bf16_ulp(1.0) == math.ldexp(1.0, -7)
    assert bf16_ulp(1.5) == math.ldexp(1.0, -7)
    assert bf16_ulp(15.9375) == 0.0625
    assert bf16_ulp(16.0) == 0.125
    assert bf16_ulp(31.875) == 0.125
    assert bf16_ulp(32.0) == 0.25

    # Symmetry for negative logits
    assert bf16_ulp(-1.0) == bf16_ulp(1.0)
    assert bf16_ulp(-16.0) == 0.125
    assert bf16_ulp(-15.9375) == 0.0625
    assert bf16_ulp(-23.125) == 0.125

    # Zero, negative zero, and subnormal range
    assert bf16_ulp(0.0) == BF16_MIN_SUBNORMAL
    assert bf16_ulp(-0.0) == BF16_MIN_SUBNORMAL
    assert bf16_ulp(math.ldexp(1.0, -126)) == BF16_MIN_SUBNORMAL
    assert bf16_ulp(math.ldexp(1.0, -127)) == BF16_MIN_SUBNORMAL
    assert bf16_ulp(-math.ldexp(1.0, -133)) == BF16_MIN_SUBNORMAL

    # Non-finite boundary inputs
    assert math.isnan(bf16_ulp(math.nan))
    assert math.isinf(bf16_ulp(math.inf))
    assert math.isinf(bf16_ulp(-math.inf))


def test_top2_metrics_and_low_margin_threshold_boundaries() -> None:
    # At top-1 = 16.0, 1 bf16 ULP = 0.125, 2 ULP = 0.25.
    # Margin = 0.125 (< 0.25) -> flagged.
    v_low = np.array([1.0, 16.0, 15.875, -2.0], dtype=np.float32)
    m_low = top2_metrics(v_low)
    assert m_low["top1"] == 1
    assert m_low["top2"] == 2
    assert m_low["margin"] == pytest.approx(0.125)
    assert m_low["bf16_ulp"] == 0.125
    assert m_low["low_margin_flagged"] is True

    # Margin = 0.25 (== 2 ULP, NOT strictly under 2 ULP) -> not flagged.
    v_exact_2ulp = np.array([1.0, 16.0, 15.75, -2.0], dtype=np.float32)
    m_exact = top2_metrics(v_exact_2ulp)
    assert m_exact["margin"] == pytest.approx(0.25)
    assert m_exact["low_margin_flagged"] is False

    # Negative top-1 logit (-16.0, ULP = 0.125, 2 ULP = 0.25): margin = 0.125 -> flagged.
    v_neg = np.array([-20.0, -16.0, -16.125], dtype=np.float32)
    m_neg = top2_metrics(v_neg)
    assert m_neg["top1"] == 1
    assert m_neg["top2"] == 2
    assert m_neg["margin"] == pytest.approx(0.125)
    assert m_neg["bf16_ulp"] == 0.125
    assert m_neg["low_margin_flagged"] is True

    # Exact tie at zero: lowest index wins, margin = 0.0 < 2 * 2^-133 -> flagged.
    v_tie_zero = np.array([-1.0, 0.0, 0.0, -0.5], dtype=np.float32)
    m_tie = top2_metrics(v_tie_zero)
    assert m_tie["top1"] == 1
    assert m_tie["top2"] == 2
    assert m_tie["margin"] == 0.0
    assert m_tie["bf16_ulp"] == BF16_MIN_SUBNORMAL
    assert m_tie["low_margin_flagged"] is True


def test_compare_step_logits_checks_both_stacks_independently() -> None:
    # Stock margin is 0.5 (>= 0.25, unflagged), patched margin is 0.125 (< 0.25, flagged).
    stock = np.array([16.0, 15.5, 0.0, -4.0], dtype=np.float32)
    patched = np.array([16.0, 15.875, 0.0, -4.0], dtype=np.float32)
    rec = compare_step_logits(
        step_idx=3,
        stock_logits=stock,
        patched_logits=patched,
        stock_input_token=42,
        patched_input_token=42,
    )
    assert rec["step"] == 3
    assert rec["step_1based"] == 4
    assert rec["inputs_identical"] is True
    assert rec["stock_low_margin_flagged"] is False
    assert rec["patched_low_margin_flagged"] is True
    assert rec["low_margin_flagged"] is True
    assert rec["max_abs_diff"] == pytest.approx(0.375)
    assert rec["top1_match"] is True


def test_append_parity_markdown_preserves_existing_bytes_and_is_idempotent(tmp_path: Path) -> None:
    md_path = tmp_path / "parity.md"
    original = b"# Existing Report\n\nLine with exact number `0.093750`.\n"
    md_path.write_bytes(original)

    sec1 = f"{SECTION_MARKER}\n\nFirst run content.\n"
    prefix1, out1 = append_parity_markdown(md_path, sec1)
    assert prefix1 == original
    assert out1.startswith(original)
    assert SECTION_MARKER.encode("utf-8") in out1

    sec2 = f"{SECTION_MARKER}\n\nSecond run content.\n"
    prefix2, out2 = append_parity_markdown(md_path, sec2)
    assert prefix2 == original
    assert out2.startswith(original)
    assert b"Second run content." in out2
    assert b"First run content." not in out2


def test_natural_prompt_source_verification() -> None:
    meta = verify_natural_prompt_source()
    assert meta["sha256"] == NATURAL_PROMPT_SHA256
    assert meta["file"] == "lang/README.md"
    assert meta["line_start"] == 3
    assert meta["line_end"] == 3
    assert meta["matches_current_repo_file"] is True
