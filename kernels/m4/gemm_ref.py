"""MLX reference specification for M4 DENSE fp16/bf16 GEMM (NOT 4-bit quantized_matmul)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
from kernels.baselines import make_inputs as _base_make_inputs

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
QWEN_CONFIG_PATH = REPO_ROOT / "models" / "qwen3.5-9b-mlx-4bit" / "config.json"

DTYPES = ["fp16", "bf16"]
IS_REDUCTION = True
PERF_BASELINE_LABEL = "mlx_native: mx.matmul(a, b) [DENSE fp16/bf16 GEMM, NOT 4-bit quantized]"
CORRECTNESS_REFERENCE_LABEL = (
    "fp32_accumulated: mx.matmul(a.astype(mx.float32), b.astype(mx.float32)).astype(a.dtype)"
)

# Contract v0.2 odd/small GEMM shapes + odd-tailed shapes
CONTRACT_ODD_SHAPES: list[tuple[int, int, int]] = [
    (1, 1, 1),
    (7, 13, 31),
    (33, 65, 127),
    (256, 256, 256),
    (1, 17, 63),
    (17, 33, 65),
    (63, 129, 257),
    (65, 127, 33),
]


def load_qwen35_9b_projections(config_path: Path = QWEN_CONFIG_PATH) -> dict[str, tuple[int, int]]:
    """Read Qwen3.5-9B dense projection (K, N) dimensions from config.json."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    tc = cfg["text_config"]
    hidden = int(tc["hidden_size"])          # 4096
    inter = int(tc["intermediate_size"])     # 12288
    # QKV total projection output width = 2 * hidden (8192) per M4 spec (4096 -> 8192)
    return {
        "qkv": (hidden, hidden * 2),         # K=4096, N=8192
        "ffn_gate_up": (hidden, inter),      # K=4096, N=12288
        "ffn_down": (inter, hidden),         # K=12288, N=4096
    }


QWEN_M_VALUES: tuple[int, ...] = (1, 512, 2048)


def qwen35_9b_mnk_shapes() -> list[tuple[str, int, int, int]]:
    """Return all (proj_name, M, N, K) dense GEMM shapes for Qwen3.5-9B evaluation."""
    projs = load_qwen35_9b_projections()
    out: list[tuple[str, int, int, int]] = []
    for proj_name, (k, n) in projs.items():
        for m in QWEN_M_VALUES:
            out.append((proj_name, m, n, k))
    return out


def make_gemm_inputs(
    m: int,
    n: int,
    k: int,
    *,
    dtype: str = "fp16",
    seed: int = 0,
) -> tuple[mx.array, mx.array]:
    """Deterministic scaled Gaussian inputs avoiding fp16/bf16 overflow on K up to 12288."""
    # Scale ~ 1 / sqrt(K) keeps output O(1) so fp16/bf16 dynamic range stays clean
    scale = max(0.015, min(0.25, 1.0 / (k ** 0.5)))
    a, b = _base_make_inputs((m, k), (k, n), dtype=dtype, seed=seed, scale=scale)
    return a, b


def reference(a: mx.array, b: mx.array) -> mx.array:
    """Native MLX DENSE GEMM performance baseline (`mx.matmul`)."""
    return mx.matmul(a, b)


def perf_reference(a: mx.array, b: mx.array) -> mx.array:
    """Explicit alias for native MLX DENSE GEMM performance baseline (`mx.matmul`)."""
    return mx.matmul(a, b)


def correctness_reference(a: mx.array, b: mx.array) -> mx.array:
    """FP32-accumulated reference per Contract v0.2."""
    return mx.matmul(a.astype(mx.float32), b.astype(mx.float32)).astype(a.dtype)


def gemm_flops(m: int, n: int, k: int) -> int:
    """Compulsory FLOPs for dense C[M, N] = A[M, K] @ B[K, N]: 2 * M * N * K."""
    return 2 * m * n * k


def gemm_m_min_bytes(m: int, n: int, k: int, bytes_per_elem: int) -> int:
    """Compulsory DRAM traffic: read A[M,K] + read B[K,N] + write C[M,N]."""
    return (m * k + k * n + m * n) * bytes_per_elem


# Support `python -m lang run kernels/m4/gemm.x --ref kernels/m4/gemm_ref.py`
TEST_SHAPES = [[1, 1, 1], [7, 13, 31], [33, 65, 127], [256, 256, 256]]
BENCH_SHAPES = [[512, 8192, 4096]]


def make_inputs(shape: tuple[int, ...], *, dtype: str = "fp16", seed: int = 0) -> tuple[mx.array, mx.array]:
    """Adapter for `lang.cli` expecting (M, N, K) shape tuples."""
    if len(shape) == 3:
        m, n, k = int(shape[0]), int(shape[1]), int(shape[2])
    else:
        m, n, k = int(shape[0]), int(shape[1]), int(shape[1])
    return make_gemm_inputs(m, n, k, dtype=dtype, seed=seed)


def m_min_bytes(shape: tuple[int, ...], bytes_per_elem: int) -> int:
    m, n, k = int(shape[0]), int(shape[1]), int(shape[2])
    return gemm_m_min_bytes(m, n, k, bytes_per_elem)
