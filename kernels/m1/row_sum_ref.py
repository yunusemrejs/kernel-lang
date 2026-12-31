"""MLX reference specification for M1 row_sum (Eval Task T04).

Separates the performance baseline (what MLX 0.33.0 actually ships: native
``mx.sum(x, axis=-1)`` with no cast wrapper) from the Contract v0.2 correctness
reference (FP32-accumulated reduction for fp16/bf16 inputs, since MLX 0.33.0
native ``mx.sum`` accumulates in fp16/bf16 rather than fp32).
"""

from __future__ import annotations

import math
import mlx.core as mx
from kernels.baselines import (
    make_inputs as _base_make_inputs,
    row_sum as _mlx_row_sum_native,
    row_sum_fp32_acc as _mlx_row_sum_fp32_acc,
)

DTYPES = ["fp32", "fp16", "bf16"]
# Contract v0.2 2D test shapes plus odd/sub-threadgroup widths (1, 7, 15, 31, 33)
TEST_SHAPES = [
    [1, 1],
    [1, 7],
    [3, 15],
    [1, 13],
    [7, 31],
    [5, 33],
    [17, 257],
    [63, 129],
    [512, 4096],
    [1024, 4096],
]
BENCH_SHAPES = [[4096, 4096], [1024, 4096]]
IS_REDUCTION = True
PERF_BASELINE_LABEL = "mlx_native: mx.sum(x, axis=-1) (no cast wrapper)"
CORRECTNESS_REFERENCE_LABEL = (
    "fp32_accumulated: mx.sum(x.astype(mx.float32), axis=-1).astype(x.dtype) "
    "(Contract v0.2 requires fp32 accumulation for fp16/bf16 reductions)"
)


def make_inputs(shape: tuple[int, ...], *, dtype: str = "fp32", seed: int = 0) -> tuple[mx.array, ...]:
    """Match kernels/tests/test_baselines.py unit-output-variance scaling (1/sqrt(K))."""
    k_dim = shape[-1]
    return _base_make_inputs(shape, dtype=dtype, seed=seed, scale=1.0 / math.sqrt(k_dim))


def reference(x: mx.array) -> mx.array:
    """Native MLX performance baseline: ``mx.sum(x, axis=-1)`` with no extra cast wrapper."""
    return _mlx_row_sum_native(x)


def perf_reference(x: mx.array) -> mx.array:
    """Explicit alias for native MLX performance baseline (``mx.sum(x, axis=-1)``)."""
    return _mlx_row_sum_native(x)


def correctness_reference(x: mx.array) -> mx.array:
    """FP32-accumulated reference required by Contract v0.2 for fp16/bf16 reductions."""
    return _mlx_row_sum_fp32_acc(x)


def m_min_bytes(shape: tuple[int, ...], bytes_per_elem: int) -> int:
    """Compulsory DRAM bytes: read x [M, N], write out [M] = (M * N + M) * sizeof(T)."""
    m, n = shape[0], shape[1]
    return (m * n + m) * bytes_per_elem
