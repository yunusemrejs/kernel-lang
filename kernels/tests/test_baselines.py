"""Correctness and boundary test suite for kernels/ MLX baselines (contract v0.1)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from kernels import (
    BASELINE_REGISTRY,
    CONTRACT_VERSION,
    check_allclose,
    ensure_metal_device,
    gelu,
    gemm,
    load_and_validate_contract,
    make_inputs,
    row_max,
    row_sum,
    row_sum_fp32_acc,
    silu_mul,
    softmax_last_axis,
)

CONTRACT: dict[str, Any] = load_and_validate_contract()
SHAPES_1D: list[tuple[int, ...]] = [tuple(s) for s in CONTRACT["correctness"]["test_shapes"]["1d"]]
SHAPES_2D: list[tuple[int, ...]] = [tuple(s) for s in CONTRACT["correctness"]["test_shapes"]["2d"]]
SHAPES_3D: list[tuple[int, ...]] = [tuple(s) for s in CONTRACT["correctness"]["test_shapes"]["3d"]]
ALL_TENSOR_SHAPES: list[tuple[int, ...]] = SHAPES_1D + SHAPES_2D + SHAPES_3D
GEMM_SHAPES: list[tuple[int, int, int]] = [
    (int(m), int(n), int(k)) for m, n, k in CONTRACT["correctness"]["test_shapes"]["gemm_mnk"]
]
DTYPES: list[str] = ["fp32", "fp16"]

_SQRT_2_OVER_PI = np.float32(math.sqrt(2.0 / math.pi))
_GELU_COEFF = np.float32(0.044715)


# ---------------------------------------------------------------------------
# Pure FP32 NumPy reference implementations
# ---------------------------------------------------------------------------


def _to_fp32_np(arr: mx.array) -> np.ndarray:
    mx.eval(arr)
    return np.asarray(arr.astype(mx.float32), dtype=np.float32)


def _ref_silu_mul(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    yf = y.astype(np.float32, copy=False)
    # Numerically stable sigmoid in fp32
    sig = np.where(
        xf >= 0.0,
        np.float32(1.0) / (np.float32(1.0) + np.exp(-xf)),
        np.exp(xf) / (np.float32(1.0) + np.exp(xf)),
    )
    return (xf * sig * yf).astype(np.float32)


def _ref_gelu(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    inner = _SQRT_2_OVER_PI * (xf + _GELU_COEFF * xf * xf * xf)
    return (np.float32(0.5) * xf * (np.float32(1.0) + np.tanh(inner))).astype(np.float32)


def _ref_row_sum(x: np.ndarray) -> np.ndarray:
    return np.sum(x.astype(np.float32, copy=False), axis=-1, dtype=np.float32)


def _ref_row_max(x: np.ndarray) -> np.ndarray:
    return np.max(x.astype(np.float32, copy=False), axis=-1).astype(np.float32)


def _ref_softmax_last_axis(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    shifted = xf - np.max(xf, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return (exp_x / np.sum(exp_x, axis=-1, keepdims=True)).astype(np.float32)


def _ref_gemm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a.astype(np.float32, copy=False) @ b.astype(np.float32, copy=False)).astype(np.float32)


def _seed_for(tag: str, shape: tuple[int, ...], dtype_name: str) -> int:
    acc = 17
    for ch in f"{tag}:{shape}:{dtype_name}":
        acc = (acc * 31 + ord(ch)) & 0xFFFFFFFF
    return acc


# ---------------------------------------------------------------------------
# Contract & device invariants
# ---------------------------------------------------------------------------


def test_contract_version_and_metal_device() -> None:
    assert CONTRACT_VERSION == "0.2"
    loaded = load_and_validate_contract()
    assert loaded["version"] == "0.2"
    assert loaded["contract_version"] == "0.2"
    assert mx.default_device() == mx.Device(mx.gpu, 0)
    assert ensure_metal_device() == mx.Device(mx.gpu, 0)
    assert set(BASELINE_REGISTRY.keys()) == {
        "silu_mul",
        "gelu",
        "row_sum",
        "row_max",
        "softmax_last_axis",
        "gemm",
    }


# ---------------------------------------------------------------------------
# 1. Elementwise baselines: silu_mul and gelu
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", DTYPES)
@pytest.mark.parametrize("shape", ALL_TENSOR_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_silu_mul_correctness(shape: tuple[int, ...], dtype_name: str) -> None:
    x, y = make_inputs(shape, shape, dtype=dtype_name, seed=_seed_for("silu_mul", shape, dtype_name))
    actual = silu_mul(x, y)
    assert actual.shape == shape
    assert actual.dtype == x.dtype

    expected = _ref_silu_mul(_to_fp32_np(x), _to_fp32_np(y))
    res = check_allclose(actual, expected, dtype_name, CONTRACT)
    assert res, f"silu_mul failed on shape={shape}, dtype={dtype_name}: {res}"
    assert not res.scaled_atol_applied


@pytest.mark.parametrize("dtype_name", DTYPES)
@pytest.mark.parametrize("shape", ALL_TENSOR_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_gelu_correctness(shape: tuple[int, ...], dtype_name: str) -> None:
    (x,) = make_inputs(shape, dtype=dtype_name, seed=_seed_for("gelu", shape, dtype_name))
    actual = gelu(x)
    assert actual.shape == shape
    assert actual.dtype == x.dtype

    expected = _ref_gelu(_to_fp32_np(x))
    res = check_allclose(actual, expected, dtype_name, CONTRACT)
    assert res, f"gelu failed on shape={shape}, dtype={dtype_name}: {res}"
    assert not res.scaled_atol_applied


# ---------------------------------------------------------------------------
# 2. Reduction baselines: row_sum and row_max
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", DTYPES)
@pytest.mark.parametrize("shape", ALL_TENSOR_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_row_sum_correctness(shape: tuple[int, ...], dtype_name: str) -> None:
    k_dim = shape[-1]
    # Unit-output-variance scaling (1/sqrt(K)) keeps reduced outputs O(1) for clean fp32/fp16 parity.
    (x,) = make_inputs(
        shape,
        dtype=dtype_name,
        seed=_seed_for("row_sum", shape, dtype_name),
        scale=1.0 / math.sqrt(k_dim),
    )
    actual = row_sum(x)
    assert actual.shape == shape[:-1]
    assert actual.dtype == x.dtype

    expected = _ref_row_sum(_to_fp32_np(x))
    reduction_k = k_dim if (k_dim > 256 and dtype_name == "fp16") else None
    res = check_allclose(actual, expected, dtype_name, CONTRACT, reduction_k=reduction_k)
    assert res, f"row_sum failed on shape={shape}, dtype={dtype_name}: {res}"


@pytest.mark.parametrize("dtype_name", DTYPES)
@pytest.mark.parametrize("shape", ALL_TENSOR_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_row_max_correctness(shape: tuple[int, ...], dtype_name: str) -> None:
    (x,) = make_inputs(shape, dtype=dtype_name, seed=_seed_for("row_max", shape, dtype_name))
    actual = row_max(x)
    assert actual.shape == shape[:-1]
    assert actual.dtype == x.dtype

    expected = _ref_row_max(_to_fp32_np(x))
    res = check_allclose(actual, expected, dtype_name, CONTRACT)
    assert res, f"row_max failed on shape={shape}, dtype={dtype_name}: {res}"
    assert res.max_abs_err == 0.0


# ---------------------------------------------------------------------------
# 3. Softmax baseline: softmax_last_axis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", DTYPES)
@pytest.mark.parametrize("shape", ALL_TENSOR_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_softmax_last_axis_correctness(shape: tuple[int, ...], dtype_name: str) -> None:
    (x,) = make_inputs(shape, dtype=dtype_name, seed=_seed_for("softmax", shape, dtype_name))
    actual = softmax_last_axis(x)
    assert actual.shape == shape
    assert actual.dtype == x.dtype

    expected = _ref_softmax_last_axis(_to_fp32_np(x))
    res = check_allclose(actual, expected, dtype_name, CONTRACT)
    assert res, f"softmax_last_axis failed on shape={shape}, dtype={dtype_name}: {res}"

    # Conservation invariant: probabilities along last axis sum to ~1 and are non-negative.
    actual_np = _to_fp32_np(actual)
    assert float(np.min(actual_np)) >= 0.0
    row_sums = np.sum(actual_np, axis=-1)
    prob_tol = 1e-4 if dtype_name == "fp32" else 1e-2
    assert np.allclose(row_sums, 1.0, atol=prob_tol, rtol=0.0)


# ---------------------------------------------------------------------------
# 4. GEMM baseline: gemm (fp32 and fp16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", DTYPES)
@pytest.mark.parametrize("mnk", GEMM_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}x{s[2]}")
def test_gemm_correctness(mnk: tuple[int, int, int], dtype_name: str) -> None:
    m, n, k = mnk
    seed = _seed_for("gemm", mnk, dtype_name)
    # Xavier weight scaling on B (1/sqrt(K)) keeps matmul outputs O(1) variance.
    (a,) = make_inputs((m, k), dtype=dtype_name, seed=seed, scale=1.0)
    (b,) = make_inputs((k, n), dtype=dtype_name, seed=seed + 1, scale=1.0 / math.sqrt(k))
    actual = gemm(a, b)
    assert actual.shape == (m, n)
    assert actual.dtype == a.dtype

    expected = _ref_gemm(_to_fp32_np(a), _to_fp32_np(b))
    reduction_k = k if (k > 256 and dtype_name == "fp16") else None
    res = check_allclose(actual, expected, dtype_name, CONTRACT, reduction_k=reduction_k)
    assert res, f"gemm failed on mnk={mnk}, dtype={dtype_name}: {res}"


def test_large_k_fp16_unscaled_fp32_accumulation() -> None:
    """Verify row_sum_fp32_acc and gemm accumulate in fp32 on unscaled unit-variance K=4096 inputs."""
    (x,) = make_inputs((2048, 4096), dtype="fp16", seed=77, scale=1.0)
    actual_sum = row_sum_fp32_acc(x)
    expected_sum = _ref_row_sum(_to_fp32_np(x))
    res_sum = check_allclose(actual_sum, expected_sum, "fp16", CONTRACT, reduction_k=4096)
    assert res_sum, f"unscaled fp16 row_sum_fp32_acc(2048, 4096) failed: {res_sum}"

    a, b = make_inputs((1, 4096), (4096, 4096), dtype="fp16", seed=88, scale=1.0)
    actual_mm = gemm(a, b)
    expected_mm = _ref_gemm(_to_fp32_np(a), _to_fp32_np(b))
    res_mm = check_allclose(actual_mm, expected_mm, "fp16", CONTRACT, reduction_k=4096)
    assert res_mm, f"unscaled fp16 gemm(1, 4096, 4096) failed: {res_mm}"


def test_mlx_native_row_sum_fp16_bf16_accumulation_evidence() -> None:
    """Document & verify MLX 0.33.0 native mx.sum(x, axis=-1) dtype and non-fp32 accumulation."""
    # fp16: output dtype is float16 and intermediate [40000, 40000, -40000] overflows fp16 (max 65504)
    ov = mx.array(np.array([[40000.0, 40000.0, -40000.0, 0.0]], dtype=np.float16), dtype=mx.float16)
    out_fp16 = row_sum(ov)
    out_fp16_f32acc = row_sum_fp32_acc(ov)
    mx.eval(out_fp16, out_fp16_f32acc)
    assert out_fp16.dtype == mx.float16
    assert math.isinf(float(out_fp16.astype(mx.float32).item()))
    assert float(out_fp16_f32acc.astype(mx.float32).item()) == pytest.approx(40000.0)

    # bf16: output dtype is bfloat16 and [256.0, 0.5*8] loses all 0.5 increments (bf16 ULP at 256 is 2.0)
    bf_arr = mx.array(np.array([[256.0] + [0.5] * 8], dtype=np.float32), dtype=mx.bfloat16)
    out_bf16 = row_sum(bf_arr)
    out_bf16_f32acc = row_sum_fp32_acc(bf_arr)
    mx.eval(out_bf16, out_bf16_f32acc)
    assert out_bf16.dtype == mx.bfloat16
    assert float(out_bf16.astype(mx.float32).item()) == pytest.approx(256.0)
    assert float(out_bf16_f32acc.astype(mx.float32).item()) == pytest.approx(260.0)


# ---------------------------------------------------------------------------
# Numerical stability & adversarial / negative boundary tests
# ---------------------------------------------------------------------------


def test_softmax_extreme_shifted_logits_no_nan_or_inf() -> None:
    base_f32 = np.array([[1000.0, 1001.0, 999.0], [-1000.0, -999.5, -1001.0]], dtype=np.float32)
    out_f32 = softmax_last_axis(mx.array(base_f32, dtype=mx.float32))
    assert check_allclose(out_f32, _ref_softmax_last_axis(base_f32), "fp32", CONTRACT)

    base_f16 = np.array([[50.0, 51.0, 49.0], [-50.0, -49.5, -51.0]], dtype=np.float16)
    out_f16 = softmax_last_axis(mx.array(base_f16, dtype=mx.float16))
    assert check_allclose(
        out_f16, _ref_softmax_last_axis(base_f16.astype(np.float32)), "fp16", CONTRACT
    )


def test_check_allclose_scaling_policy_and_negative_boundaries() -> None:
    # Base fp16 tolerance: rtol=1e-2, atol=1e-2. Error of 0.025 on zero fails base atol,
    # passes K=4096 scaled atol (0.01 * sqrt(4096/256) = 0.04), and fails for K=256 and fp32.
    expected = np.zeros((4,), dtype=np.float32)
    actual_fp16 = mx.array(np.full((4,), 0.025, dtype=np.float16))

    res_base = check_allclose(actual_fp16, expected, "fp16", CONTRACT)
    assert not res_base
    assert not res_base.scaled_atol_applied
    assert res_base.atol == pytest.approx(1e-2)

    res_k256 = check_allclose(actual_fp16, expected, "fp16", CONTRACT, reduction_k=256)
    assert not res_k256
    assert not res_k256.scaled_atol_applied
    assert res_k256.atol == pytest.approx(1e-2)

    res_k4096 = check_allclose(actual_fp16, expected, "fp16", CONTRACT, reduction_k=4096)
    assert res_k4096
    assert res_k4096.scaled_atol_applied
    assert res_k4096.atol == pytest.approx(1e-2 * math.sqrt(4096.0 / 256.0))
    assert res_k4096.rtol == pytest.approx(1e-2)  # rtol is never relaxed

    # fp32 MUST NEVER scale atol even when reduction_k > 256
    actual_fp32 = mx.array(np.full((4,), 2e-5, dtype=np.float32))
    res_fp32 = check_allclose(actual_fp32, expected, "fp32", CONTRACT, reduction_k=4096)
    assert not res_fp32
    assert not res_fp32.scaled_atol_applied
    assert res_fp32.atol == pytest.approx(1e-5)

    # NaN / Inf in actual MUST fail even if expected also has NaN / Inf
    for bad_val in (np.nan, np.inf, -np.inf):
        bad_mx = mx.array(np.array([0.0, bad_val], dtype=np.float32))
        assert not check_allclose(bad_mx, np.array([0.0, 0.0], dtype=np.float32), "fp32", CONTRACT)
        assert not check_allclose(bad_mx, np.array([0.0, bad_val], dtype=np.float32), "fp32", CONTRACT)

    # Shape mismatch fails cleanly
    assert not check_allclose(mx.zeros((2, 3), dtype=mx.float32), np.zeros((3, 2), dtype=np.float32), "fp32", CONTRACT)

    # Invalid reduction_k rejected
    with pytest.raises(ValueError):
        check_allclose(actual_fp16, expected, "fp16", CONTRACT, reduction_k=0)
    with pytest.raises(ValueError):
        check_allclose(actual_fp16, expected, "fp16", CONTRACT, reduction_k=-16)


def test_contract_loader_rejects_bad_version_and_missing_file(tmp_path: Path) -> None:
    bad_contract = tmp_path / "bad_v9.9.json"
    bad_contract.write_text(json.dumps({"version": "9.9", "correctness": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Contract version mismatch"):
        load_and_validate_contract(bad_contract)

    with pytest.raises(FileNotFoundError):
        load_and_validate_contract(tmp_path / "nonexistent.json")


def test_make_inputs_determinism_and_validation() -> None:
    a1, b1 = make_inputs((7, 13), (13, 5), dtype="fp16", seed=1234)
    a2, b2 = make_inputs([(7, 13), (13, 5)], dtype="fp16", seed=1234)
    a3, _ = make_inputs((7, 13), (13, 5), dtype="fp16", seed=1235)
    assert np.array_equal(_to_fp32_np(a1), _to_fp32_np(a2))
    assert np.array_equal(_to_fp32_np(b1), _to_fp32_np(b2))
    assert not np.array_equal(_to_fp32_np(a1), _to_fp32_np(a3))

    with pytest.raises(ValueError):
        make_inputs()
    with pytest.raises(ValueError):
        make_inputs((0, 4), dtype="fp32")
    with pytest.raises(ValueError):
        make_inputs((-3, 4), dtype="fp32")
    with pytest.raises(ValueError):
        make_inputs((True, 4), dtype="fp32")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_inputs((4, 4), dtype="int32")
    with pytest.raises(ValueError):
        make_inputs((4, 4), dtype="fp32", scale=0.0)
    with pytest.raises(ValueError):
        make_inputs((4, 4), dtype="fp32", distribution="cauchy")


def test_baseline_input_guards() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        silu_mul(mx.ones((4, 5)), mx.ones((4, 6)))
    with pytest.raises(ValueError, match="dtype mismatch"):
        silu_mul(mx.ones((4, 5), dtype=mx.float32), mx.ones((4, 5), dtype=mx.float16))
    with pytest.raises(ValueError, match="rank >= 2"):
        gemm(mx.ones((4,)), mx.ones((4, 4)))
    with pytest.raises(ValueError, match="inner dimension mismatch"):
        gemm(mx.ones((4, 5)), mx.ones((6, 7)))
    with pytest.raises(ValueError, match="dtype mismatch"):
        gemm(mx.ones((4, 5), dtype=mx.float32), mx.ones((5, 4), dtype=mx.float16))
    with pytest.raises(ValueError, match="float16 and float32"):
        gemm(mx.ones((4, 5), dtype=mx.int32), mx.ones((5, 4), dtype=mx.int32))
    with pytest.raises(ValueError, match="rank >= 1"):
        row_sum(mx.array(1.0))
    with pytest.raises(ValueError, match="rank >= 1"):
        row_max(mx.array(1.0))
    with pytest.raises(ValueError, match="rank >= 1"):
        softmax_last_axis(mx.array(1.0))
    with pytest.raises(ValueError, match="rank >= 1"):
        gelu(mx.array(1.0))
