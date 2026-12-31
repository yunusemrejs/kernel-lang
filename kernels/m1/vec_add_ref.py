"""MLX reference specification for M1 vec_add (Eval Task T01)."""

from __future__ import annotations

import mlx.core as mx

DTYPES = ["fp32", "fp16", "bf16"]
# Contract v0.2 1D test shapes (includes odd, non-pow2, and sub-threadgroup sizes 1, 7, 15, 31, 33)
TEST_SHAPES = [[1], [7], [15], [31], [33], [127], [255], [1000], [1024], [4096]]
BENCH_SHAPES = [[4194304], [16777216]]
IS_REDUCTION = False


def reference(a: mx.array, b: mx.array) -> mx.array:
    """Native MLX elementwise addition reference."""
    return mx.add(a, b)


def m_min_bytes(shape: tuple[int, ...], bytes_per_elem: int) -> int:
    """Compulsory DRAM bytes: read a, read b, write out = 3 * N * sizeof(T)."""
    n = 1
    for d in shape:
        n *= d
    return 3 * n * bytes_per_elem
