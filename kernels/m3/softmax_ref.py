"""MLX reference specification for M3 last-axis softmax (`softmax.x` and `tiled_softmax.x`)."""

from __future__ import annotations

import mlx.core as mx
from kernels.baselines import (
    make_inputs as _base_make_inputs,
    softmax_last_axis as _mlx_softmax_native,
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
    [256, 1024],
    [512, 4096],
    [1024, 4096],
]
BENCH_SHAPES = [[1024, 4096], [2048, 4096]]
IS_REDUCTION = True
PERF_BASELINE_LABEL = "mlx_native: mx.softmax(x, axis=-1)"
CORRECTNESS_REFERENCE_LABEL = (
    "fp32_accumulated: mx.softmax(x.astype(mx.float32), axis=-1).astype(x.dtype)"
)


def make_inputs(shape: tuple[int, ...], *, dtype: str = "fp32", seed: int = 0) -> tuple[mx.array, ...]:
    return _base_make_inputs(shape, dtype=dtype, seed=seed, scale=1.0)


def reference(x: mx.array) -> mx.array:
    """Native MLX performance baseline: `mx.softmax(x, axis=-1)`."""
    return _mlx_softmax_native(x)


def perf_reference(x: mx.array) -> mx.array:
    """Explicit alias for native MLX performance baseline (`mx.softmax(x, axis=-1)`)."""
    return _mlx_softmax_native(x)


def correctness_reference(x: mx.array) -> mx.array:
    """FP32-accumulated reference per Contract v0.2."""
    return mx.softmax(x.astype(mx.float32), axis=-1).astype(x.dtype)


def m_min_bytes(shape: tuple[int, ...], bytes_per_elem: int) -> int:
    """Compulsory DRAM bytes: 1 read of x [M, N] + 1 write of out [M, N]."""
    m, n = shape[0], shape[1]
    return 2 * m * n * bytes_per_elem
