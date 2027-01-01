"""Unit tests for M5 8k step-45 spike diagnostic helpers."""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from kernels.m5.run_m5_parity_spike_8k import (
    SECTION_5_MARKER,
    compare_logit_pair_detailed,
    compare_prefill_caches,
    compare_tensor_pair_f64,
    extract_active_cache_tensors,
    softmax_distribution_stats,
)
from kernels.m5.run_m5_parity_steps import append_parity_markdown


def test_softmax_distribution_stats_uniform_and_peaked() -> None:
    # Uniform over 4 classes: H_nats = ln(4), H_bits = 2.0, probs = 0.25
    u = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    du = softmax_distribution_stats(u)
    assert du["entropy_nats"] == pytest.approx(math.log(4.0), rel=1e-12)
    assert du["entropy_bits"] == pytest.approx(2.0, rel=1e-12)
    assert du["effective_vocab_size"] == pytest.approx(4.0, rel=1e-12)
    assert du["top1_prob"] == pytest.approx(0.25, rel=1e-12)
    assert du["margin"] == 0.0

    # Peaked distribution: huge margin, near-zero entropy, numerically stable under large offset
    p = np.array([1000.0, 950.0, 900.0, 800.0], dtype=np.float32)
    dp = softmax_distribution_stats(p)
    assert dp["top1"] == 0
    assert dp["top2"] == 1
    assert dp["margin"] == pytest.approx(50.0)
    assert dp["top1_prob"] == pytest.approx(1.0, abs=1e-12)
    assert dp["entropy_nats"] == pytest.approx(0.0, abs=1e-12)
    assert dp["entropy_bits"] == pytest.approx(0.0, abs=1e-12)


def test_compare_logit_pair_detailed_constant_shift_and_bit_identity() -> None:
    ref = np.array([10.0, 5.0, -2.0, -8.0], dtype=np.float32)

    same = compare_logit_pair_detailed(
        45, ref, ref.copy(), ref_input_token=1, cand_input_token=1, include_distribution_stats=True
    )
    assert same["bit_identical"] is True
    assert same["max_abs_diff"] == 0.0
    assert same["prob_tv_distance"] == 0.0
    assert same["kl_ref_to_cand_nats"] == pytest.approx(0.0, abs=1e-15)

    # Constant shift +3.0 changes raw cosine and max_abs, but leaves centered cosine = 1 and softmax TV = 0.
    shifted = ref + np.float32(3.0)
    sh = compare_logit_pair_detailed(
        45, ref, shifted, ref_input_token=1, cand_input_token=1, include_distribution_stats=True
    )
    assert sh["bit_identical"] is False
    assert sh["max_abs_diff"] == pytest.approx(3.0)
    assert sh["signed_diff_mean"] == pytest.approx(3.0)
    assert sh["centered_cosine_similarity"] == pytest.approx(1.0, rel=1e-12)
    assert sh["prob_tv_distance"] == pytest.approx(0.0, abs=1e-12)
    assert sh["cosine_similarity"] < 1.0


def test_extract_active_cache_tensors_excludes_unused_kv_capacity() -> None:
    class FakeKVCache:
        def __init__(self, keys: mx.array, values: mx.array, offset: int) -> None:
            self.keys = keys
            self.values = values
            self.offset = offset

    class FakeArraysCache:
        def __init__(self, items: list[mx.array | None]) -> None:
            self.cache = items

    # Active prefix [0:3] is identical; unused tail [3:8] differs wildly -> must be excluded!
    k_ref = np.zeros((1, 2, 8, 4), dtype=np.float32)
    k_cand = np.zeros((1, 2, 8, 4), dtype=np.float32)
    k_ref[:, :, :3, :] = 1.5
    k_cand[:, :, :3, :] = 1.5
    k_cand[:, :, 3:, :] = 999.0

    v_ref = np.ones((1, 2, 8, 4), dtype=np.float32)
    v_cand = np.ones((1, 2, 8, 4), dtype=np.float32)
    v_cand[:, :, 1, 0] = 2.0
    v_cand[:, :, 5:, :] = -500.0

    rc0 = FakeKVCache(mx.array(k_ref), mx.array(v_ref), offset=3)
    cc0 = FakeKVCache(mx.array(k_cand), mx.array(v_cand), offset=3)

    extracted = extract_active_cache_tensors(rc0)
    assert len(extracted) == 2
    assert extracted[0]["active_shape"] == [1, 2, 3, 4]
    assert extracted[0]["allocated_capacity"] == 8
    assert extracted[0]["excluded_unused_tokens"] == 5

    arr_ref = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    arr_cand = np.array([[1.0, 2.5], [3.0, 4.0]], dtype=np.float32)
    rc1 = FakeArraysCache([mx.array(arr_ref), mx.array(arr_ref)])
    cc1 = FakeArraysCache([mx.array(arr_ref), mx.array(arr_cand)])

    cmp_res = compare_prefill_caches([rc0, rc1], [cc0, cc1])
    assert cmp_res["num_layers"] == 2
    assert cmp_res["all_bit_identical"] is False

    l0_keys = cmp_res["layers"][0]["tensors"][0]
    assert l0_keys["tensor_name"] == "keys"
    assert l0_keys["bit_identical"] is True
    assert l0_keys["max_abs"] == 0.0
    assert l0_keys["excluded_unused_tokens"] == 5

    l0_vals = cmp_res["layers"][0]["tensors"][1]
    assert l0_vals["tensor_name"] == "values"
    assert l0_vals["max_abs"] == pytest.approx(1.0)
    # 1*2*3*4 = 24 elements, all 1.0 -> ref_l2 = sqrt(24); 2 heads at [:, :, 1, 0] differ by 1.0 -> diff_l2 = sqrt(2)
    assert l0_vals["rel_l2"] == pytest.approx(math.sqrt(2.0) / math.sqrt(24.0), rel=1e-12)

    l1_rec = cmp_res["layers"][1]["tensors"][1]
    assert l1_rec["tensor_name"] == "recurrent_state"
    assert l1_rec["max_abs"] == pytest.approx(0.5)
    assert l1_rec["rel_l2"] == pytest.approx(0.5 / math.sqrt(30.0), rel=1e-12)


def test_compare_tensor_pair_f64_zero_ref_eps() -> None:
    z = np.zeros((2, 2), dtype=np.float32)
    c = np.zeros((2, 2), dtype=np.float32)
    st = compare_tensor_pair_f64(z, c)
    assert st["bit_identical"] is True
    assert st["rel_l2"] == 0.0
    assert st["rel_max_abs"] == 0.0


def test_append_section_5_preserves_section_4_bytes(tmp_path: Path) -> None:
    md_path = tmp_path / "parity.md"
    original = b"# Report\n\n## 4. Existing Section 4\n\nExact line.\n"
    md_path.write_bytes(original)

    sec5 = f"{SECTION_5_MARKER}\n\nNew Section 5 findings.\n"
    prefix, combined = append_parity_markdown(md_path, sec5, section_marker=SECTION_5_MARKER)
    assert prefix == original
    assert combined.startswith(original)
    assert b"## 4. Existing Section 4" in combined
    assert SECTION_5_MARKER.encode("utf-8") in combined
