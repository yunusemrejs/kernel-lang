"""Native Apple Silicon MLX baselines for kernel-lang v0.1.

Implements the four frozen baseline categories on Apple Silicon Metal GPU using MLX:
  1. Elementwise: ``silu_mul``, ``gelu`` (tanh approximation)
  2. Reduction:   ``row_sum``, ``row_max``
  3. Softmax:     ``softmax_last_axis``
  4. GEMM:        ``gemm`` (``fp16`` and ``fp32``)

Also provides deterministic input generation (``make_inputs``) and contract-pinned
numerical validation (``check_allclose``) governed by ``lang/contract/v0.1.json``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import mlx.core as mx
import numpy as np

_SQRT_2_OVER_PI: float = math.sqrt(2.0 / math.pi)
_GELU_TANH_COEFF: float = 0.044715
_SCALED_ATOL_K_THRESHOLD: int = 256
_SCALABLE_DTYPES: frozenset[str] = frozenset({"fp16", "f16", "bf16"})

# O(1) dtype lookup: alias -> (mlx dtype, numpy storage dtype, canonical contract key)
_DTYPE_TABLE: dict[str, tuple[mx.Dtype, type[np.floating[Any]], str]] = {
    "fp32": (mx.float32, np.float32, "fp32"),
    "f32": (mx.float32, np.float32, "fp32"),
    "fp16": (mx.float16, np.float16, "fp16"),
    "f16": (mx.float16, np.float16, "fp16"),
    "bf16": (mx.bfloat16, np.float32, "bf16"),
}

_GEMM_SUPPORTED_DTYPES: frozenset[mx.Dtype] = frozenset({mx.float16, mx.float32})
_LOW_PRECISION_FLOAT_DTYPES: frozenset[mx.Dtype] = frozenset({mx.float16, mx.bfloat16})

# Shapeless compiled single-pass Metal kernels so elementwise and low-precision
# FP32-accumulated reductions avoid multi-pass DRAM traffic and per-shape recompile.
_silu_mul_compiled = mx.compile(
    lambda x, y: x * mx.sigmoid(x) * y,
    shapeless=True,
)
_gelu_compiled = mx.compile(
    lambda x: 0.5 * x * (1.0 + mx.tanh(_SQRT_2_OVER_PI * (x + _GELU_TANH_COEFF * x * x * x))),
    shapeless=True,
)
_row_sum_fp32_acc_compiled = mx.compile(
    lambda x: mx.sum(x.astype(mx.float32), axis=-1).astype(x.dtype),
    shapeless=True,
)


def resolve_dtype(dtype_name: str) -> tuple[mx.Dtype, type[np.floating[Any]], str]:
    """Resolve a contract dtype string (fp32/f32/fp16/f16/bf16) to MLX and NumPy dtypes."""
    if not isinstance(dtype_name, str) or dtype_name not in _DTYPE_TABLE:
        supported = ", ".join(sorted(_DTYPE_TABLE))
        raise ValueError(f"Unsupported dtype {dtype_name!r}; expected one of: {supported}")
    return _DTYPE_TABLE[dtype_name]


def ensure_metal_device() -> mx.Device:
    """Assert that MLX defaults to Apple Silicon Metal GPU device 0."""
    device = mx.default_device()
    expected = mx.Device(mx.gpu, 0)
    if device != expected:
        raise RuntimeError(f"Expected MLX default device {expected}, got {device}")
    return device


# ---------------------------------------------------------------------------
# 1. Elementwise baselines
# ---------------------------------------------------------------------------


def silu_mul(x: mx.array, y: mx.array) -> mx.array:
    """Fused-target SiLU-gated elementwise product: ``x * sigmoid(x) * y``."""
    if x.shape != y.shape:
        raise ValueError(f"silu_mul shape mismatch: x.shape={x.shape} vs y.shape={y.shape}")
    if x.dtype != y.dtype:
        raise ValueError(f"silu_mul dtype mismatch: x.dtype={x.dtype} vs y.dtype={y.dtype}")
    return _silu_mul_compiled(x, y)


def gelu(x: mx.array) -> mx.array:
    """GELU tanh approximation: ``0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))``."""
    if x.ndim < 1:
        raise ValueError(f"gelu requires rank >= 1 tensor, got ndim={x.ndim}")
    return _gelu_compiled(x)


# ---------------------------------------------------------------------------
# 2. Reduction baselines
# ---------------------------------------------------------------------------


def row_sum(x: mx.array) -> mx.array:
    """Native MLX last-axis sum baseline: ``mx.sum(x, axis=-1)`` with no cast wrapper.

    Verified empirically on MLX 0.33.0 (Apple M1 Pro Metal):
      - Output dtype matches input dtype (``fp16 -> fp16``, ``bf16 -> bf16``, ``fp32 -> fp32``).
      - Internal accumulation is NOT promoted to fp32 for ``fp16`` or ``bf16``
        (e.g., fp16 ``[40000, 40000, -40000]`` overflows to ``inf``; bf16
        ``[256, 0.5*8]`` returns ``256.0`` instead of ``260.0``).

    This function is the performance baseline named ``mlx_native`` (what MLX
    actually ships). For Contract v0.2 FP32-accumulated correctness checking on
    fp16/bf16 inputs, use :func:`row_sum_fp32_acc` separately.
    """
    if x.ndim < 1:
        raise ValueError(f"row_sum requires rank >= 1 tensor, got ndim={x.ndim}")
    return mx.sum(x, axis=-1)


def row_sum_fp32_acc(x: mx.array) -> mx.array:
    """FP32-accumulated cast-reduce-cast reference for Contract v0.2 correctness checks.

    NOT a native MLX performance baseline: ``mx.compile`` on MLX 0.33.0 does not
    fuse ``astype(mx.float32)`` into ``mx.sum`` and materializes a full FP32
    intermediate tensor in DRAM. Use only for FP32-accumulation correctness
    reference or separately labeled cast-wrapper comparison.
    """
    if x.ndim < 1:
        raise ValueError(f"row_sum_fp32_acc requires rank >= 1 tensor, got ndim={x.ndim}")
    if x.dtype in _LOW_PRECISION_FLOAT_DTYPES:
        return _row_sum_fp32_acc_compiled(x)
    return mx.sum(x, axis=-1)


def row_max(x: mx.array) -> mx.array:
    """Reduce max along the last axis."""
    if x.ndim < 1:
        raise ValueError(f"row_max requires rank >= 1 tensor, got ndim={x.ndim}")
    return mx.max(x, axis=-1)


# ---------------------------------------------------------------------------
# 3. Softmax baseline
# ---------------------------------------------------------------------------


def softmax_last_axis(x: mx.array) -> mx.array:
    """Numerically stable softmax along the last axis."""
    if x.ndim < 1:
        raise ValueError(f"softmax_last_axis requires rank >= 1 tensor, got ndim={x.ndim}")
    return mx.softmax(x, axis=-1)


# ---------------------------------------------------------------------------
# 4. GEMM baseline
# ---------------------------------------------------------------------------


def gemm(a: mx.array, b: mx.array) -> mx.array:
    """Matrix multiplication ``a @ b`` supporting ``fp16`` (``mx.float16``) and ``fp32`` (``mx.float32``)."""
    if a.ndim < 2 or b.ndim < 2:
        raise ValueError(
            f"gemm requires rank >= 2 inputs, got a.ndim={a.ndim}, b.ndim={b.ndim}"
        )
    if a.shape[-1] != b.shape[-2]:
        raise ValueError(
            f"gemm inner dimension mismatch: a.shape={a.shape}, b.shape={b.shape}"
        )
    if a.dtype != b.dtype:
        raise ValueError(f"gemm dtype mismatch: a.dtype={a.dtype} vs b.dtype={b.dtype}")
    if a.dtype not in _GEMM_SUPPORTED_DTYPES:
        raise ValueError(
            f"gemm supports only float16 and float32, got {a.dtype}"
        )
    return mx.matmul(a, b)


# ---------------------------------------------------------------------------
# Deterministic input generation
# ---------------------------------------------------------------------------


def _normalize_shapes(shapes: tuple[Any, ...]) -> list[tuple[int, ...]]:
    if not shapes:
        raise ValueError("make_inputs requires at least one shape")

    raw_shapes: Sequence[Any]
    if (
        len(shapes) == 1
        and isinstance(shapes[0], (list, tuple))
        and len(shapes[0]) > 0
        and isinstance(shapes[0][0], (list, tuple))
    ):
        raw_shapes = shapes[0]
    else:
        raw_shapes = shapes

    normalized: list[tuple[int, ...]] = []
    for raw in raw_shapes:
        if not isinstance(raw, (list, tuple)) or len(raw) == 0:
            raise ValueError(f"Invalid shape {raw!r}; expected non-empty sequence of positive ints")
        dims: list[int] = []
        for dim in raw:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
                raise ValueError(f"Invalid dimension {dim!r} in shape {raw!r}; must be positive int")
            dims.append(dim)
        normalized.append(tuple(dims))
    return normalized


def make_inputs(
    *shapes: Sequence[int] | Sequence[Sequence[int]],
    dtype: str = "fp32",
    seed: int = 0,
    scale: float = 1.0,
    distribution: str = "normal",
) -> tuple[mx.array, ...]:
    """Generate deterministic MLX input arrays from a seeded NumPy RNG.

    Accepts either variadic shapes ``make_inputs((M, K), (K, N), dtype="fp16")``
    or a single sequence of shapes ``make_inputs([(M, K), (K, N)], dtype="fp16")``.
    Always returns a tuple of ``mx.array`` evaluated on the active MLX device.
    """
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be finite and > 0, got {scale!r}")
    if distribution not in ("normal", "uniform"):
        raise ValueError(
            f"Unsupported distribution {distribution!r}; expected 'normal' or 'uniform'"
        )

    mx_dtype, np_dtype, _ = resolve_dtype(dtype)
    norm_shapes = _normalize_shapes(shapes)
    rng = np.random.default_rng(seed)

    arrays: list[mx.array] = []
    for shape in norm_shapes:
        if distribution == "normal":
            raw_np = rng.standard_normal(size=shape) * scale
        else:
            raw_np = rng.uniform(-scale, scale, size=shape)
        cast_np = np.asarray(raw_np, dtype=np_dtype)
        arrays.append(mx.array(cast_np, dtype=mx_dtype))

    mx.eval(*arrays)
    return tuple(arrays)


# ---------------------------------------------------------------------------
# Contract-governed numerical correctness checking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AllcloseResult:
    """Structured result for ``check_allclose``; truthy iff ``passed`` is True."""

    passed: bool
    dtype: str
    rtol: float
    atol: float
    base_atol: float
    scaled_atol_applied: bool
    reduction_k: int | None
    max_abs_err: float
    max_rel_err: float
    num_mismatches: int
    total_elements: int
    shape_actual: tuple[int, ...]
    shape_expected: tuple[int, ...]
    reason: str = ""

    def __bool__(self) -> bool:
        return self.passed


def check_allclose(
    actual_mx: mx.array,
    expected_np: np.ndarray,
    dtype_name: str,
    contract: Mapping[str, Any],
    *,
    reduction_k: int | None = None,
) -> AllcloseResult:
    """Validate ``actual_mx`` against FP32 NumPy reference using contract v0.1 tolerances.

    Implements ``lang/contract/v0.1.json``'s exact formula:
        ``abs(actual - expected) <= atol + rtol * abs(expected) && isfinite(actual) == isfinite(expected)``

    When ``reduction_k`` is explicitly provided with ``reduction_k > 256`` for
    ``fp16``/``f16``/``bf16`` reductions or GEMM, scales ``atol`` by
    ``sqrt(reduction_k / 256.0)`` while keeping ``rtol`` strictly unchanged.
    """
    _, _, canonical_dtype = resolve_dtype(dtype_name)

    if "correctness" not in contract or "tolerances" not in contract["correctness"]:
        raise ValueError("Invalid contract: missing correctness.tolerances")
    tolerances = contract["correctness"]["tolerances"]
    if dtype_name in tolerances:
        tol_spec = tolerances[dtype_name]
    elif canonical_dtype in tolerances:
        tol_spec = tolerances[canonical_dtype]
    else:
        raise ValueError(f"Contract does not define tolerance for dtype {dtype_name!r}")

    rtol = float(tol_spec["rtol"])
    base_atol = float(tol_spec["atol"])
    atol = base_atol
    scaled_atol_applied = False

    if reduction_k is not None:
        if isinstance(reduction_k, bool) or not isinstance(reduction_k, int) or reduction_k <= 0:
            raise ValueError(f"reduction_k must be a positive int, got {reduction_k!r}")
        if reduction_k > _SCALED_ATOL_K_THRESHOLD and dtype_name in _SCALABLE_DTYPES:
            atol = base_atol * math.sqrt(reduction_k / float(_SCALED_ATOL_K_THRESHOLD))
            scaled_atol_applied = True

    mx.eval(actual_mx)
    # Cast via mx.float32 before NumPy conversion so bf16 is also supported safely.
    actual_f64 = np.asarray(actual_mx.astype(mx.float32), dtype=np.float64)
    expected_f64 = np.asarray(expected_np, dtype=np.float64)

    if actual_f64.shape != expected_f64.shape:
        return AllcloseResult(
            passed=False,
            dtype=canonical_dtype,
            rtol=rtol,
            atol=atol,
            base_atol=base_atol,
            scaled_atol_applied=scaled_atol_applied,
            reduction_k=reduction_k,
            max_abs_err=float("inf"),
            max_rel_err=float("inf"),
            num_mismatches=int(max(actual_f64.size, expected_f64.size)),
            total_elements=int(expected_f64.size),
            shape_actual=tuple(actual_f64.shape),
            shape_expected=tuple(expected_f64.shape),
            reason=f"shape mismatch: actual={actual_f64.shape} vs expected={expected_f64.shape}",
        )

    actual_finite = np.isfinite(actual_f64)
    expected_finite = np.isfinite(expected_f64)
    finite_match = actual_finite == expected_finite
    both_finite = actual_finite & expected_finite

    safe_actual = np.where(both_finite, actual_f64, 0.0)
    safe_expected = np.where(both_finite, expected_f64, 0.0)
    abs_diff = np.abs(safe_actual - safe_expected)
    threshold = atol + rtol * np.abs(safe_expected)
    within_tol = np.less_equal(abs_diff, threshold)

    # Non-finite values fail abs(actual - expected) <= tol under IEEE-754 semantics.
    passed_mask = finite_match & both_finite & within_tol
    num_mismatches = int(np.count_nonzero(~passed_mask))
    total_elements = int(expected_f64.size)
    passed = num_mismatches == 0

    if np.any(both_finite):
        finite_abs = abs_diff[both_finite]
        max_abs_err = float(np.max(finite_abs))
        denom = np.maximum(np.abs(expected_f64[both_finite]), 1e-12)
        max_rel_err = float(np.max(finite_abs / denom))
    else:
        max_abs_err = float("inf") if not passed else 0.0
        max_rel_err = float("inf") if not passed else 0.0

    reason = ""
    if not passed:
        if not bool(np.all(finite_match)):
            reason = "non-finite mismatch (NaN/Inf)"
        elif not bool(np.all(actual_finite)):
            reason = "non-finite values encountered"
        else:
            reason = (
                f"{num_mismatches}/{total_elements} elements exceeded "
                f"atol={atol:.3e}, rtol={rtol:.3e} "
                f"(max_abs_err={max_abs_err:.3e}, max_rel_err={max_rel_err:.3e})"
            )

    return AllcloseResult(
        passed=passed,
        dtype=canonical_dtype,
        rtol=rtol,
        atol=atol,
        base_atol=base_atol,
        scaled_atol_applied=scaled_atol_applied,
        reduction_k=reduction_k,
        max_abs_err=max_abs_err,
        max_rel_err=max_rel_err,
        num_mismatches=num_mismatches,
        total_elements=total_elements,
        shape_actual=tuple(actual_f64.shape),
        shape_expected=tuple(expected_f64.shape),
        reason=reason,
    )


@dataclass(frozen=True)
class BaselineSpec:
    """Metadata descriptor for each MLX baseline kernel."""

    name: str
    category: str
    fn: Callable[..., mx.array]
    arity: int
    is_reduction_or_gemm: bool


BASELINE_REGISTRY: dict[str, BaselineSpec] = {
    "silu_mul": BaselineSpec("silu_mul", "elementwise", silu_mul, 2, False),
    "gelu": BaselineSpec("gelu", "elementwise", gelu, 1, False),
    "row_sum": BaselineSpec("row_sum", "reduction", row_sum, 1, True),
    "row_max": BaselineSpec("row_max", "reduction", row_max, 1, True),
    "softmax_last_axis": BaselineSpec("softmax_last_axis", "softmax", softmax_last_axis, 1, True),
    "gemm": BaselineSpec("gemm", "gemm", gemm, 2, True),
}

__all__ = [
    "AllcloseResult",
    "BASELINE_REGISTRY",
    "BaselineSpec",
    "check_allclose",
    "ensure_metal_device",
    "gelu",
    "gemm",
    "make_inputs",
    "resolve_dtype",
    "row_max",
    "row_sum",
    "row_sum_fp32_acc",
    "silu_mul",
    "softmax_last_axis",
]
