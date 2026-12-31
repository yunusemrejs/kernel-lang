"""Reference implementations, Qwen3.5-9B 4-bit weight loader, and roofline helpers for M5 QMM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
QWEN_MODEL_DIR = REPO_ROOT / "models" / "qwen3.5-9b-mlx-4bit"

# Real Qwen3.5-9B 4-bit affine projections in strict Part C execution order
QWEN_4BIT_PROJECTIONS: tuple[tuple[str, str, int, int], ...] = (
    ("ffn_gate_up", "language_model.model.layers.0.mlp.gate_proj", 12288, 4096),
    ("qkv", "language_model.model.layers.3.self_attn.q_proj", 8192, 4096),
    ("4096x4096", "language_model.model.layers.3.self_attn.o_proj", 4096, 4096),
    ("ffn_down", "language_model.model.layers.0.mlp.down_proj", 4096, 12288),
)

QWEN_PREFILL_M_VALUES: tuple[int, ...] = (512, 2048, 8192)

# Odd/small shapes with K multiple of group_size=64
QMM_ODD_SHAPES: tuple[tuple[int, int, int], ...] = (
    (1, 1, 64),
    (7, 13, 64),
    (17, 33, 128),
    (33, 65, 192),
    (63, 127, 256),
    (65, 129, 64),
    (128, 128, 128),
)

_MX_DTYPES = {
    "bf16": mx.bfloat16,
    "fp16": mx.float16,
    "f16": mx.float16,
    "fp32": mx.float32,
    "f32": mx.float32,
}

_WEIGHT_SHARD_CACHE: dict[str, dict[str, mx.array]] = {}


def load_qwen35_9b_4bit_weight(projection: str) -> dict[str, Any]:
    """Load real 4-bit affine (w_packed, scales, biases) from models/qwen3.5-9b-mlx-4bit/."""
    match = next((p for p in QWEN_4BIT_PROJECTIONS if p[0] == projection), None)
    if match is None:
        raise ValueError(f"Unknown projection {projection!r}; expected one of {[p[0] for p in QWEN_4BIT_PROJECTIONS]}")
    name, prefix, expected_n, expected_k = match

    index_path = QWEN_MODEL_DIR / "model.safetensors.index.json"
    wmap = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    shard_name = wmap[f"{prefix}.weight"]
    if shard_name not in _WEIGHT_SHARD_CACHE:
        _WEIGHT_SHARD_CACHE[shard_name] = mx.load(str(QWEN_MODEL_DIR / shard_name))
    shard = _WEIGHT_SHARD_CACHE[shard_name]

    w_packed = shard[f"{prefix}.weight"]
    scales = shard[f"{prefix}.scales"]
    biases = shard[f"{prefix}.biases"]
    mx.eval(w_packed, scales, biases)

    n = int(w_packed.shape[0])
    k = int(w_packed.shape[1]) * 8
    if n != expected_n or k != expected_k:
        raise ValueError(f"{name} shape mismatch: expected ({expected_n}, {expected_k}), got ({n}, {k})")

    return {
        "projection": name,
        "tensor_prefix": prefix,
        "shard": shard_name,
        "N": n,
        "K": k,
        "group_size": 64,
        "bits": 4,
        "w_packed": w_packed,
        "scales": scales,
        "biases": biases,
    }


def make_synthetic_qmm_inputs(
    m: int,
    n: int,
    k: int,
    *,
    dtype: str = "bf16",
    group_size: int = 64,
    seed: int = 42,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Generate deterministic MLX-format 4-bit affine inputs (x, w_packed, scales, biases)."""
    if k % group_size != 0:
        raise ValueError(f"K={k} must be divisible by group_size={group_size}")
    mx_dt = _MX_DTYPES[dtype]
    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal((m, k), dtype=np.float32) * 0.5
    w_float_np = rng.standard_normal((n, k), dtype=np.float32) * 0.1
    x = mx.array(x_np, dtype=mx_dt)
    w_float = mx.array(w_float_np, dtype=mx_dt)
    w_packed, scales, biases = mx.quantize(w_float, group_size=group_size, bits=4, mode="affine")
    mx.eval(x, w_packed, scales, biases)
    return x, w_packed, scales, biases


def make_activations(m: int, k: int, *, dtype: str = "bf16", seed: int = 42) -> mx.array:
    """Generate deterministic bf16/fp16/fp32 activations matching realistic LLM scale."""
    mx_dt = _MX_DTYPES[dtype]
    mx.random.seed(seed)
    x = mx.random.normal((m, k), dtype=mx_dt)
    mx.eval(x)
    return x


def mlx_qmm_reference(
    x: mx.array,
    w_packed: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int = 64,
) -> mx.array:
    """Exact MLX 4-bit affine quantized_matmul reference."""
    return mx.quantized_matmul(
        x,
        w_packed,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=group_size,
        bits=4,
        mode="affine",
    )


def qmm_flops(m: int, n: int, k: int) -> float:
    """Compulsory GEMM FLOPs: 2 * M * N * K."""
    return float(2 * m * n * k)


def qmm_m_min_bytes(m: int, n: int, k: int, *, bpe: int = 2, group_size: int = 64) -> float:
    """Compulsory DRAM bytes for 4-bit affine QMM: x + w_packed + scales + biases + y."""
    x_bytes = m * k * bpe
    w_bytes = n * (k // 8) * 4
    sb_bytes = 2 * n * (k // group_size) * bpe
    y_bytes = m * n * bpe
    return float(x_bytes + w_bytes + sb_bytes + y_bytes)
