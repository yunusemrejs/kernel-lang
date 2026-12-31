"""Unit tests for the M5 runtime-only mlx-lm monkeypatch (`kernels/m5/mlx_lm_patch.py`)."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from kernels.m5.mlx_lm_patch import (
    _ORIG_QUANTIZED_LINEAR_CALL,
    _ORIG_QUANTIZED_MATMUL,
    get_patch_stats,
    patched_mlx_lm,
    reset_patch_stats,
)


class _MiniModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj_a = nn.QuantizedLinear(128, 64, bias=False, group_size=64, bits=4, mode="affine")
        self.proj_b = nn.QuantizedLinear(64, 32, bias=True, group_size=64, bits=4, mode="affine")
        # Cast scales/biases to bf16 to match Qwen3.5-9B 4-bit MLX format
        for layer in (self.proj_a, self.proj_b):
            layer.scales = layer.scales.astype(mx.bfloat16)
            layer.biases = layer.biases.astype(mx.bfloat16)
            if "bias" in layer:
                layer.bias = layer.bias.astype(mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        return self.proj_b(self.proj_a(x))


def test_patch_routes_m_gt_1_and_keeps_decode_m1_on_stock() -> None:
    mx.random.seed(7)
    model = _MiniModel()
    x_prefill = mx.random.normal((1, 17, 128), dtype=mx.bfloat16)
    x_decode = mx.random.normal((1, 1, 128), dtype=mx.bfloat16)
    mx.eval(x_prefill, x_decode)

    ref_prefill = model(x_prefill)
    ref_decode = model(x_decode)
    mx.eval(ref_prefill, ref_decode)

    with patched_mlx_lm(model, fp32_layers=("proj_b",), track_stats=True) as info:
        assert info["installed"] is True
        assert info["tagged_quantized_linear_layers"] == 2
        assert info["fp32_layers"] == ["proj_b"]

        # Prefill (M = 17 > 1): proj_a uses half, proj_b uses float
        out_prefill = model(x_prefill)
        mx.eval(out_prefill)
        pf_stats = get_patch_stats()
        assert pf_stats["patched_calls_half"] == 1
        assert pf_stats["patched_calls_float"] == 1
        assert pf_stats["stock_m1_calls"] == 0

        # Decode (M = 1): MUST stay 100% on stock mx.quantized_matmul
        reset_patch_stats()
        out_decode = model(x_decode)
        mx.eval(out_decode)
        dc_stats = get_patch_stats()
        assert dc_stats["patched_calls_half"] == 0
        assert dc_stats["patched_calls_float"] == 0
        assert dc_stats["stock_m1_calls"] == 2

    # Clean restore after exiting context manager
    assert nn.QuantizedLinear.__call__ is _ORIG_QUANTIZED_LINEAR_CALL
    assert mx.quantized_matmul is _ORIG_QUANTIZED_MATMUL

    # Numerical parity
    np.testing.assert_allclose(
        np.asarray(out_prefill.astype(mx.float32)),
        np.asarray(ref_prefill.astype(mx.float32)),
        atol=0.05,
        rtol=0.02,
    )
    np.testing.assert_array_equal(
        np.asarray(out_decode.astype(mx.float32)),
        np.asarray(ref_decode.astype(mx.float32)),
    )


def test_patch_negative_boundaries_fall_back_to_stock() -> None:
    mx.random.seed(11)
    # 8-bit layer must stay on stock
    ql_8bit = nn.QuantizedLinear(128, 64, bias=False, group_size=64, bits=8, mode="affine")
    ql_8bit.scales = ql_8bit.scales.astype(mx.bfloat16)
    ql_8bit.biases = ql_8bit.biases.astype(mx.bfloat16)

    # group_size=32 layer must stay on stock
    ql_g32 = nn.QuantizedLinear(128, 64, bias=False, group_size=32, bits=4, mode="affine")
    ql_g32.scales = ql_g32.scales.astype(mx.bfloat16)
    ql_g32.biases = ql_g32.biases.astype(mx.bfloat16)

    # K % 64 != 0 (K=96, group_size=32) or direct mx.quantized_matmul with transpose=False
    x = mx.random.normal((2, 5, 128), dtype=mx.bfloat16)
    mx.eval(x)

    ref_8 = ql_8bit(x)
    ref_g32 = ql_g32(x)
    mx.eval(ref_8, ref_g32)

    with patched_mlx_lm(track_stats=True):
        o8 = ql_8bit(x)
        og32 = ql_g32(x)
        mx.eval(o8, og32)
        st = get_patch_stats()
        assert st["patched_calls_half"] == 0
        assert st["patched_calls_float"] == 0
        assert st["stock_other_calls"] == 2

    np.testing.assert_array_equal(np.asarray(o8.astype(mx.float32)), np.asarray(ref_8.astype(mx.float32)))
    np.testing.assert_array_equal(np.asarray(og32.astype(mx.float32)), np.asarray(ref_g32.astype(mx.float32)))
