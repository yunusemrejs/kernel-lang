"""Per-op Metal profiler & M1 Pro roofline analyzer for Qwen3.5-9B (mlx-lm)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from model.telemetry import (  # noqa: E402
    M1_PRO_SPECS,
    capture_system_telemetry,
    compute_roofline,
    ensure_clean_site_packages_import,
    summarize_telemetry_delta,
)

_IMPORT_HYGIENE = ensure_clean_site_packages_import(_REPO_ROOT)

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx_lm  # noqa: E402
from mlx_lm.models.activations import swiglu  # noqa: E402
from mlx_lm.models.base import (  # noqa: E402
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import ArraysCache, KVCache  # noqa: E402
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk  # noqa: E402

DEFAULT_MLX_DIR = _REPO_ROOT / "models" / "qwen3.5-9b-mlx-4bit"
DEFAULT_OUT = _REPO_ROOT / "tmp" / "ops_profile.json"
DEFAULT_LLAMA_JSON = _REPO_ROOT / "tmp" / "llamacpp_profile.json"
DEFAULT_MLX_JSON = _REPO_ROOT / "tmp" / "mlxlm_profile.json"


def _time_fn(
    fn: Callable[[], Any],
    warmup: int,
    repeats: int,
    inner: int = 1,
) -> dict[str, Any]:
    """Time an MLX GPU op, batching `inner` calls per Metal sync to amortize host submit latency."""
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()

    # Auto-calibrate inner batch count if caller passed inner=0 so command buffer >= 6 ms
    if inner <= 0:
        t_probe0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        mx.synchronize()
        probe_ms = max((time.perf_counter() - t_probe0) * 1000.0, 0.05)
        if probe_ms < 4.0:
            inner = min(32, max(4, int(10.0 / probe_ms)))
        else:
            inner = 1

    samples_ms: list[float] = []
    for _ in range(repeats):
        mx.synchronize()
        t0 = time.perf_counter()
        if inner == 1:
            out = fn()
            mx.eval(out)
        else:
            outs = [fn() for _ in range(inner)]
            mx.eval(outs)
        mx.synchronize()
        samples_ms.append(((time.perf_counter() - t0) * 1000.0) / inner)

    return {
        "median_ms": round(statistics.median(samples_ms), 4),
        "mean_ms": round(statistics.mean(samples_ms), 4),
        "min_ms": round(min(samples_ms), 4),
        "max_ms": round(max(samples_ms), 4),
        "inner_batch": inner,
        "samples_ms": [round(x, 4) for x in samples_ms],
    }


def _linear_roofline_terms(mod: nn.Module, seq_len: int) -> tuple[float, float]:
    """Return (m_min_bytes, f_min_flops) for an nn.Linear or nn.QuantizedLinear."""
    if isinstance(mod, nn.QuantizedLinear):
        out_dim = int(mod.weight.shape[0])
        bits = int(mod.bits)
        gs = int(mod.group_size)
        in_dim = int(mod.weight.shape[1]) * (32 // bits)
        w_bytes = float(mod.weight.nbytes + mod.scales.nbytes + (mod.biases.nbytes if mod.biases is not None else 0))
    else:
        out_dim, in_dim = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        w_bytes = float(mod.weight.nbytes)
    act_bytes = 2.0  # bfloat16 activations
    m_min = seq_len * in_dim * act_bytes + w_bytes + seq_len * out_dim * act_bytes
    f_min = 2.0 * seq_len * in_dim * out_dim
    return m_min, f_min


def _time_qmm_group(
    specs: list[tuple[str, nn.Module, mx.array]],
    seq_len: int,
    warmup: int,
    repeats: int,
    inner: int,
) -> dict[str, Any]:
    ops: dict[str, Any] = {}
    tot_ms = tot_m = tot_f = 0.0
    for name, mod, inp in specs:
        t = _time_fn(lambda m=mod, i=inp: m(i), warmup, repeats, inner=inner)
        m_b, f_op = _linear_roofline_terms(mod, seq_len)
        t["roofline"] = compute_roofline(m_b, f_op, t["median_ms"] / 1000.0)
        ops[name] = t
        tot_ms += t["median_ms"]
        tot_m += m_b
        tot_f += f_op
    return {"median_ms": round(tot_ms, 4), "roofline": compute_roofline(tot_m, tot_f, tot_ms / 1000.0), "sub_ops": ops}


def _time_common_layer_ops(
    layer: Any, x: mx.array, h_norm: mx.array, h_mlp_in: mx.array,
    gate_val: mx.array, up_val: mx.array, seq_len: int, D: int, warmup: int, repeats: int, inner: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    t_in = _time_fn(lambda: layer.input_layernorm(x), warmup, repeats, inner=inner)
    t_post = _time_fn(lambda: layer.post_attention_layernorm(x), warmup, repeats, inner=inner)
    rms_ms = t_in["median_ms"] + t_post["median_ms"]
    rms_cat = {
        "median_ms": round(rms_ms, 4),
        "roofline": compute_roofline(2.0 * (4.0 * seq_len * D + 2.0 * D), 8.0 * seq_len * D, rms_ms / 1000.0),
        "sub_ops": {"input_layernorm": t_in, "post_attention_layernorm": t_post},
    }
    t_sw = _time_fn(lambda: swiglu(gate_val, up_val), warmup, repeats, inner=inner)
    t_sw["roofline"] = compute_roofline(6.0 * gate_val.size, 5.0 * gate_val.size, t_sw["median_ms"] / 1000.0)
    t_res = _time_fn(lambda: (x + h_norm, x + h_mlp_in), warmup, repeats, inner=inner)
    return rms_cat, t_sw, t_res


def _make_fixed_kv_cache(cache_len: int, n_kv: int, head_dim: int, dtype: mx.Dtype) -> KVCache:
    """Create a KVCache pre-populated to `cache_len` for matched-depth decode timing."""
    c = KVCache()
    if cache_len > 0:
        k = mx.zeros((1, n_kv, cache_len, head_dim), dtype=dtype)
        v = mx.zeros((1, n_kv, cache_len, head_dim), dtype=dtype)
        c.update_and_fetch(k, v)
        mx.eval(c.state)
    return c


def _make_fixed_ssm_cache(conv_len: int, conv_dim: int, hv: int, dv: int, dk: int, dtype: mx.Dtype) -> ArraysCache:
    c = ArraysCache(size=2)
    c[0] = mx.zeros((1, conv_len, conv_dim), dtype=dtype)
    c[1] = mx.zeros((1, hv, dv, dk), dtype=mx.float32)
    mx.eval(c.state)
    return c


def _profile_linear_layer(
    layer: Any,
    seq_len: int,
    is_decode: bool,
    dtype: mx.Dtype,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    la = layer.linear_attn
    mlp = layer.mlp
    D = la.hidden_size
    x = mx.random.normal((1, seq_len, D)).astype(dtype)
    mx.eval(x)

    # Prepare pre-inputs for isolated op benchmarking
    h_norm = layer.input_layernorm(x)
    qkv = la.in_proj_qkv(h_norm)
    z = la.in_proj_z(h_norm).reshape(1, seq_len, la.num_v_heads, la.head_v_dim)
    b = la.in_proj_b(h_norm)
    a = la.in_proj_a(h_norm)
    conv_state = mx.zeros((1, la.conv_kernel_size - 1, la.conv_dim), dtype=dtype)
    conv_in = mx.concatenate([conv_state, qkv], axis=1)
    conv_out = nn.silu(la.conv1d(conv_in))
    q, k, v = [
        t.reshape(1, seq_len, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [la.key_dim, 2 * la.key_dim], -1),
            [la.num_k_heads, la.num_k_heads, la.num_v_heads],
            [la.head_k_dim, la.head_k_dim, la.head_v_dim],
        )
    ]
    q_n, k_n = normalize_qk(q, k, inv_scale=la.head_k_dim**-0.5, eps=1e-6)
    init_state = mx.zeros((1, la.num_v_heads, la.head_v_dim, la.head_k_dim), dtype=mx.float32)
    gdn_out, _ = gated_delta_update(q_n, k_n, v, a, b, la.A_log, la.dt_bias, init_state, None, use_kernel=True)
    normed_out = la.norm(gdn_out, z).reshape(1, seq_len, -1)
    h_mlp_in = layer.post_attention_layernorm(x)
    gate_val = mlp.gate_proj(h_mlp_in)
    up_val = mlp.up_proj(h_mlp_in)
    swiglu_val = swiglu(gate_val, up_val)
    mx.eval(h_norm, qkv, z, b, a, conv_state, conv_out, q, k, v, q_n, k_n, init_state, gdn_out, normed_out, h_mlp_in, gate_val, up_val, swiglu_val)

    # Full layer timing: construct fixed cache outside closure to exclude allocation noise
    base_cache = (
        _make_fixed_ssm_cache(la.conv_kernel_size - 1, la.conv_dim, la.num_v_heads, la.head_v_dim, la.head_k_dim, dtype)
        if is_decode
        else None
    )
    base_mask = create_ssm_mask(x, base_cache) if base_cache is not None else None

    def _run_full_layer_clean() -> mx.array:
        c = ArraysCache(size=2)
        if is_decode and base_cache is not None:
            c[0], c[1] = base_cache[0], base_cache[1]
            return layer(x, mask=base_mask, cache=c)
        return layer(x, mask=None, cache=c)

    op_inner = 0
    full_layer_t = _time_fn(_run_full_layer_clean, warmup, repeats, inner=8 if is_decode else 1)

    # 1. Quantized matmuls (linear_attn projections + MLP projections)
    qmm_cat = _time_qmm_group(
        [
            ("in_proj_qkv", la.in_proj_qkv, h_norm), ("in_proj_z", la.in_proj_z, h_norm),
            ("in_proj_b", la.in_proj_b, h_norm), ("in_proj_a", la.in_proj_a, h_norm),
            ("out_proj", la.out_proj, normed_out), ("mlp_gate_proj", mlp.gate_proj, h_mlp_in),
            ("mlp_up_proj", mlp.up_proj, h_mlp_in), ("mlp_down_proj", mlp.down_proj, swiglu_val),
        ],
        seq_len, warmup, repeats, op_inner,
    )
    qmm_total_ms = qmm_cat["median_ms"]

    # 2. Linear attention recurrence (excluding linear projections)
    t_conv = _time_fn(lambda: nn.silu(la.conv1d(mx.concatenate([conv_state, qkv], axis=1))), warmup, repeats, inner=op_inner)
    conv_m = 2.0 * ((seq_len + la.conv_kernel_size - 1) * la.conv_dim + seq_len * la.conv_dim) + float(la.conv1d.weight.nbytes)
    conv_f = 2.0 * seq_len * la.conv_dim * la.conv_kernel_size + 4.0 * seq_len * la.conv_dim
    t_conv["roofline"] = compute_roofline(conv_m, conv_f, t_conv["median_ms"] / 1000.0)

    t_norm_qk = _time_fn(lambda: normalize_qk(q, k, inv_scale=la.head_k_dim**-0.5, eps=1e-6), warmup, repeats, inner=op_inner)
    nqk_m = 2.0 * 2.0 * (q.size + k.size)
    nqk_f = 4.0 * (q.size + k.size)
    t_norm_qk["roofline"] = compute_roofline(nqk_m, nqk_f, t_norm_qk["median_ms"] / 1000.0)

    t_gdn = _time_fn(
        lambda: gated_delta_update(q_n, k_n, v, a, b, la.A_log, la.dt_bias, init_state, None, use_kernel=True),
        warmup,
        repeats,
        inner=op_inner,
    )
    gdn_state_bytes = 2.0 * la.num_v_heads * la.head_v_dim * la.head_k_dim * 4.0  # fp32 state read+write
    gdn_io_bytes = 2.0 * (q_n.size + k_n.size + v.size + gdn_out.size + a.size + b.size)
    gdn_m = gdn_state_bytes + gdn_io_bytes
    gdn_f = 7.0 * seq_len * la.num_v_heads * la.head_v_dim * la.head_k_dim
    t_gdn["roofline"] = compute_roofline(gdn_m, gdn_f, t_gdn["median_ms"] / 1000.0)

    t_gnorm = _time_fn(lambda: la.norm(gdn_out, z), warmup, repeats, inner=op_inner)
    gnorm_m = 2.0 * (gdn_out.size + z.size + normed_out.size) + float(la.norm.weight.nbytes)
    gnorm_f = 9.0 * gdn_out.size
    t_gnorm["roofline"] = compute_roofline(gnorm_m, gnorm_f, t_gnorm["median_ms"] / 1000.0)

    rec_total_ms = t_conv["median_ms"] + t_norm_qk["median_ms"] + t_gdn["median_ms"] + t_gnorm["median_ms"]
    rec_m_min = conv_m + nqk_m + gdn_m + gnorm_m
    rec_f_min = conv_f + nqk_f + gdn_f + gnorm_f

    # 3-5. RMSNorm, SwiGLU, residual adds
    rms_cat, t_swiglu, t_res = _time_common_layer_ops(
        layer, x, h_norm, h_mlp_in, gate_val, up_val, seq_len, D, warmup, repeats, op_inner
    )
    sum_ops_ms = qmm_total_ms + rec_total_ms + rms_cat["median_ms"] + t_swiglu["median_ms"] + t_res["median_ms"]
    ratio = sum_ops_ms / full_layer_t["median_ms"] if full_layer_t["median_ms"] > 0 else 0.0

    return {
        "layer_type": "linear_attention",
        "full_layer": full_layer_t,
        "sum_ops_ms": round(sum_ops_ms, 4),
        "reconciliation_ratio": round(ratio, 4),
        "categories": {
            "quantized_matmul": qmm_cat,
            "linear_attention_recurrence": {
                "median_ms": round(rec_total_ms, 4),
                "roofline": compute_roofline(rec_m_min, rec_f_min, rec_total_ms / 1000.0),
                "sub_ops": {"conv1d_silu": t_conv, "normalize_qk": t_norm_qk, "gated_delta_update": t_gdn, "gated_rms_norm": t_gnorm},
            },
            "rms_norm": rms_cat,
            "swiglu_activation": t_swiglu,
            "residual_add": t_res,
        },
    }


def _profile_full_attn_layer(
    layer: Any,
    seq_len: int,
    cache_len: int,
    dtype: mx.Dtype,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    attn = layer.self_attn
    mlp = layer.mlp
    D = layer.input_layernorm.weight.shape[0]
    is_decode = cache_len > 0 and seq_len == 1
    x = mx.random.normal((1, seq_len, D)).astype(dtype)
    mx.eval(x)

    h_norm = layer.input_layernorm(x)
    q_proj_out = attn.q_proj(h_norm)
    queries_raw, gate = mx.split(
        q_proj_out.reshape(1, seq_len, attn.num_attention_heads, -1), 2, axis=-1
    )
    gate_flat = gate.reshape(1, seq_len, -1)
    k_raw = attn.k_proj(h_norm)
    v_raw = attn.v_proj(h_norm)
    q_normed = attn.q_norm(queries_raw).transpose(0, 2, 1, 3)
    k_normed = attn.k_norm(k_raw.reshape(1, seq_len, attn.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
    v_t = v_raw.reshape(1, seq_len, attn.num_key_value_heads, -1).transpose(0, 2, 1, 3)

    q_rope = attn.rope(q_normed, offset=cache_len)
    k_rope = attn.rope(k_normed, offset=cache_len)
    kv_cache_fixed = _make_fixed_kv_cache(cache_len, attn.num_key_value_heads, attn.head_dim, dtype)
    k_full = mx.concatenate([kv_cache_fixed.keys[:, :, :cache_len, :], k_rope], axis=2) if is_decode else k_rope
    v_full = mx.concatenate([kv_cache_fixed.values[:, :, :cache_len, :], v_t], axis=2) if is_decode else v_t
    sdpa_mask = None if is_decode else "causal"
    sdpa_out = scaled_dot_product_attention(q_rope, k_full, v_full, cache=None, scale=attn.scale, mask=sdpa_mask)
    sdpa_flat = sdpa_out.transpose(0, 2, 1, 3).reshape(1, seq_len, -1)
    gated_out = sdpa_flat * mx.sigmoid(gate_flat)
    h_mlp_in = layer.post_attention_layernorm(x)
    gate_val = mlp.gate_proj(h_mlp_in)
    up_val = mlp.up_proj(h_mlp_in)
    swiglu_val = swiglu(gate_val, up_val)
    mx.eval(h_norm, q_proj_out, queries_raw, gate_flat, k_raw, v_raw, q_normed, k_normed, v_t, q_rope, k_rope, k_full, v_full, sdpa_out, sdpa_flat, gated_out, h_mlp_in, gate_val, up_val, swiglu_val)

    # Full layer timing: keep cache offset pinned at cache_len on every repeat
    def _run_full_layer_clean() -> mx.array:
        if is_decode:
            kv_cache_fixed.offset = cache_len
            return layer(x, mask=create_attention_mask(x, kv_cache_fixed), cache=kv_cache_fixed)
        c = KVCache()
        return layer(x, mask=create_attention_mask(x, c), cache=c)

    op_inner = 0
    full_layer_t = _time_fn(_run_full_layer_clean, warmup, repeats, inner=8 if is_decode else 1)

    # 1. Quantized matmuls (Q/K/V/O + MLP)
    qmm_cat = _time_qmm_group(
        [
            ("q_proj", attn.q_proj, h_norm), ("k_proj", attn.k_proj, h_norm),
            ("v_proj", attn.v_proj, h_norm), ("o_proj", attn.o_proj, gated_out),
            ("mlp_gate_proj", mlp.gate_proj, h_mlp_in), ("mlp_up_proj", mlp.up_proj, h_mlp_in),
            ("mlp_down_proj", mlp.down_proj, swiglu_val),
        ],
        seq_len, warmup, repeats, op_inner,
    )
    qmm_total_ms = qmm_cat["median_ms"]

    # 2. Full attention SDPA (QK-norm + RoPE + KV cache update + SDPA + output gate, excluding Q/K/V/O linears)
    def _qk_norm_rope() -> tuple[mx.array, mx.array]:
        qn = attn.q_norm(queries_raw).transpose(0, 2, 1, 3)
        kn = attn.k_norm(k_raw.reshape(1, seq_len, attn.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
        return attn.rope(qn, offset=cache_len), attn.rope(kn, offset=cache_len)

    t_qk_rope = _time_fn(_qk_norm_rope, warmup, repeats, inner=op_inner)
    qkr_m = 2.0 * 2.0 * (q_normed.size + k_normed.size)
    qkr_f = 6.0 * (q_normed.size + k_normed.size)
    t_qk_rope["roofline"] = compute_roofline(qkr_m, qkr_f, t_qk_rope["median_ms"] / 1000.0)

    def _kv_update() -> tuple[mx.array, mx.array]:
        if is_decode:
            kv_cache_fixed.offset = cache_len
            return kv_cache_fixed.update_and_fetch(k_rope, v_t)
        c = KVCache()
        return c.update_and_fetch(k_rope, v_t)

    t_kv = _time_fn(_kv_update, warmup, repeats, inner=8 if is_decode else 1)
    kv_m = 2.0 * (k_rope.size + v_t.size) * 2.0
    t_kv["roofline"] = compute_roofline(kv_m, 0.0, t_kv["median_ms"] / 1000.0)

    t_sdpa = _time_fn(
        lambda: scaled_dot_product_attention(q_rope, k_full, v_full, cache=None, scale=attn.scale, mask=sdpa_mask),
        warmup,
        repeats,
        inner=op_inner,
    )
    kv_total_len = cache_len + seq_len
    sdpa_m = 2.0 * (2.0 * seq_len * attn.num_attention_heads * attn.head_dim + 2.0 * kv_total_len * attn.num_key_value_heads * attn.head_dim)
    sdpa_f = (4.0 * attn.num_attention_heads * kv_total_len * attn.head_dim) if is_decode else (2.0 * attn.num_attention_heads * seq_len * seq_len * attn.head_dim)
    t_sdpa["roofline"] = compute_roofline(sdpa_m, sdpa_f, t_sdpa["median_ms"] / 1000.0)

    t_ogate = _time_fn(lambda: sdpa_flat * mx.sigmoid(gate_flat), warmup, repeats, inner=op_inner)
    og_m = 2.0 * 3.0 * sdpa_flat.size
    og_f = 4.0 * sdpa_flat.size
    t_ogate["roofline"] = compute_roofline(og_m, og_f, t_ogate["median_ms"] / 1000.0)

    fa_total_ms = t_qk_rope["median_ms"] + t_kv["median_ms"] + t_sdpa["median_ms"] + t_ogate["median_ms"]
    fa_m_min = qkr_m + kv_m + sdpa_m + og_m
    fa_f_min = qkr_f + sdpa_f + og_f

    # 3-5. RMSNorm, SwiGLU, residual adds
    rms_cat, t_swiglu, t_res = _time_common_layer_ops(
        layer, x, h_norm, h_mlp_in, gate_val, up_val, seq_len, D, warmup, repeats, op_inner
    )
    sum_ops_ms = qmm_total_ms + fa_total_ms + rms_cat["median_ms"] + t_swiglu["median_ms"] + t_res["median_ms"]
    ratio = sum_ops_ms / full_layer_t["median_ms"] if full_layer_t["median_ms"] > 0 else 0.0

    return {
        "layer_type": "full_attention",
        "full_layer": full_layer_t,
        "sum_ops_ms": round(sum_ops_ms, 4),
        "reconciliation_ratio": round(ratio, 4),
        "categories": {
            "quantized_matmul": qmm_cat,
            "full_attention_sdpa": {
                "median_ms": round(fa_total_ms, 4),
                "roofline": compute_roofline(fa_m_min, fa_f_min, fa_total_ms / 1000.0),
                "sub_ops": {"qk_norm_rope": t_qk_rope, "kv_cache_update": t_kv, "sdpa": t_sdpa, "output_gate_sigmoid": t_ogate},
            },
            "rms_norm": rms_cat,
            "swiglu_activation": t_swiglu,
            "residual_add": t_res,
        },
    }


def _build_runtime_comparison(llama_path: Path, mlx_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    llama_data = json.loads(llama_path.read_text(encoding="utf-8")) if llama_path.exists() else None
    mlx_data = json.loads(mlx_path.read_text(encoding="utf-8")) if mlx_path.exists() else None
    if not llama_data or not mlx_data:
        out["status"] = "incomplete_inputs"
        out["llamacpp_present"] = llama_data is not None
        out["mlxlm_present"] = mlx_data is not None
        return out

    out["status"] = "complete" if llama_data.get("regimes") else llama_data.get("status", "llamacpp_missing_regimes")
    out["llamacpp_bpw"] = llama_data.get("model", {}).get("bpw_model_size")
    out["mlxlm_effective_bpw_text"] = mlx_data.get("model", {}).get("effective_bpw_text")
    if not llama_data.get("regimes"):
        out["llamacpp_error_summary"] = llama_data.get("error_summary")
    regimes: dict[str, Any] = {}
    for reg in ("prefill_1k", "prefill_8k", "decode_1k", "decode_8k"):
        lr = llama_data["regimes"].get(reg)
        mr = mlx_data["regimes"].get(reg)
        if lr and mr:
            ratio_ms = mr["ms_per_layer"] / lr["ms_per_layer"] if lr["ms_per_layer"] > 0 else 0.0
            regimes[reg] = {
                "llamacpp_tok_s": lr["avg_ts"],
                "mlxlm_tok_s": mr["avg_ts"],
                "llamacpp_ms_per_layer": lr["ms_per_layer"],
                "mlxlm_ms_per_layer": mr["ms_per_layer"],
                "mlxlm_vs_llamacpp_latency_ratio": round(ratio_ms, 3),
                "faster_runtime": "llama.cpp" if lr["ms_per_layer"] < mr["ms_per_layer"] else "mlx-lm",
            }
    out["regimes"] = regimes
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile real Qwen3.5-9B submodules & roofline on M1 Pro")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MLX_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--llama-json", type=Path, default=DEFAULT_LLAMA_JSON)
    parser.add_argument("--mlx-json", type=Path, default=DEFAULT_MLX_JSON)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--matched-qmm", action="store_true", help="Run matched llama.cpp vs MLX per-op QMM benchmark")
    args = parser.parse_args()

    if args.matched_qmm:
        from model.profile_ops_matched import run_llama_backend_ops_perf, run_mlx_matched_qmm_perf

        matched_payload: dict[str, Any] = {
            "hardware_specs": M1_PRO_SPECS,
            "gpu_freq_gating_note": "GPU-frequency gating via powermetrics is unavailable (no sudo).",
            "llama_backend_ops": run_llama_backend_ops_perf(trials=args.repeats),
            "mlx_qmm": run_mlx_matched_qmm_perf(warmup=args.warmup, repeats=args.repeats),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(matched_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote matched ops profile to {args.out}")
        return 0

    model_dir = args.model_dir.resolve()
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config", cfg)

    before_all = capture_system_telemetry(_REPO_ROOT)
    model, _ = mlx_lm.load(str(model_dir))
    model.eval()
    mx.synchronize()

    layers = model.layers
    n_linear = sum(1 for lyr in layers if lyr.is_linear)
    n_full = sum(1 for lyr in layers if not lyr.is_linear)
    linear_idx = next(i for i, lyr in enumerate(layers) if lyr.is_linear)
    full_idx = next(i for i, lyr in enumerate(layers) if not lyr.is_linear)
    linear_layer = layers[linear_idx]
    full_layer = layers[full_idx]
    lm_head = model.language_model.lm_head
    final_norm = model.language_model.model.norm
    dtype = mx.bfloat16

    arch_info = {
        "num_hidden_layers": len(layers),
        "num_linear_attention_layers": n_linear,
        "num_full_attention_layers": n_full,
        "profiled_linear_layer_idx": linear_idx,
        "profiled_full_layer_idx": full_idx,
        "quantization": cfg.get("quantization") or cfg.get("quantization_config"),
        **{
            k: text_cfg.get(k)
            for k in (
                "full_attention_interval", "hidden_size", "intermediate_size", "head_dim",
                "num_attention_heads", "num_key_value_heads", "linear_num_key_heads",
                "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
                "linear_conv_kernel_dim", "vocab_size",
            )
        },
    }

    regime_defs = [
        ("prefill_1k", 1024, 0, False),
        ("prefill_8k", 8192, 0, False),
        ("decode_1k", 1, 1024, True),
        ("decode_8k", 1, 8192, True),
    ]

    regimes_out: dict[str, Any] = {}
    for reg_name, seq_len, cache_len, is_decode in regime_defs:
        mx.clear_cache()
        reg_before = capture_system_telemetry(_REPO_ROOT)

        lin_res = _profile_linear_layer(linear_layer, seq_len, is_decode, dtype, args.warmup, args.repeats)
        mx.clear_cache()
        fa_res = _profile_full_attn_layer(full_layer, seq_len, cache_len, dtype, args.warmup, args.repeats)
        mx.clear_cache()

        # Model-level final norm + lm_head (last token during decode; full seq during prefill, though generate only needs last token logits)
        D = int(text_cfg["hidden_size"])
        x_head = mx.random.normal((1, 1, D)).astype(dtype)
        mx.eval(x_head)
        t_fnorm = _time_fn(lambda: final_norm(x_head), args.warmup, args.repeats, inner=0)
        t_lmhead = _time_fn(lambda: lm_head(x_head), args.warmup, args.repeats, inner=0)
        lm_m, lm_f = _linear_roofline_terms(lm_head, 1)
        t_lmhead["roofline"] = compute_roofline(lm_m, lm_f, t_lmhead["median_ms"] / 1000.0)

        # Weighted model totals (ms per forward pass: full seq for prefill, 1 token for decode)
        w_qmm = n_linear * lin_res["categories"]["quantized_matmul"]["median_ms"] + n_full * fa_res["categories"]["quantized_matmul"]["median_ms"] + t_lmhead["median_ms"]
        w_lin_rec = n_linear * lin_res["categories"]["linear_attention_recurrence"]["median_ms"]
        w_fa_sdpa = n_full * fa_res["categories"]["full_attention_sdpa"]["median_ms"]
        w_rms = n_linear * lin_res["categories"]["rms_norm"]["median_ms"] + n_full * fa_res["categories"]["rms_norm"]["median_ms"] + t_fnorm["median_ms"]
        w_swiglu = n_linear * lin_res["categories"]["swiglu_activation"]["median_ms"] + n_full * fa_res["categories"]["swiglu_activation"]["median_ms"]
        w_res = n_linear * lin_res["categories"]["residual_add"]["median_ms"] + n_full * fa_res["categories"]["residual_add"]["median_ms"]

        model_sum_ops_ms = w_qmm + w_lin_rec + w_fa_sdpa + w_rms + w_swiglu + w_res
        model_full_layers_ms = n_linear * lin_res["full_layer"]["median_ms"] + n_full * fa_res["full_layer"]["median_ms"] + t_fnorm["median_ms"] + t_lmhead["median_ms"]

        def _pct(val: float) -> float:
            return round((val / model_sum_ops_ms) * 100.0, 2) if model_sum_ops_ms > 0 else 0.0

        reg_after = capture_system_telemetry(_REPO_ROOT)
        regimes_out[reg_name] = {
            "seq_len": seq_len,
            "cache_len": cache_len,
            "linear_layer": lin_res,
            "full_attention_layer": fa_res,
            "final_norm": t_fnorm,
            "lm_head_1tok": t_lmhead,
            "weighted_model_summary": {
                "total_from_full_layers_ms": round(model_full_layers_ms, 3),
                "total_from_sum_ops_ms": round(model_sum_ops_ms, 3),
                "model_reconciliation_ratio": round(model_sum_ops_ms / model_full_layers_ms, 4) if model_full_layers_ms > 0 else 0.0,
                "breakdown": {
                    "quantized_matmul": {"total_ms": round(w_qmm, 3), "pct": _pct(w_qmm)},
                    "linear_attention_recurrence": {"total_ms": round(w_lin_rec, 3), "pct": _pct(w_lin_rec)},
                    "full_attention_sdpa": {"total_ms": round(w_fa_sdpa, 3), "pct": _pct(w_fa_sdpa)},
                    "rms_norm": {"total_ms": round(w_rms, 3), "pct": _pct(w_rms)},
                    "swiglu_activation": {"total_ms": round(w_swiglu, 3), "pct": _pct(w_swiglu)},
                    "residual_add": {"total_ms": round(w_res, 3), "pct": _pct(w_res)},
                },
            },
            "telemetry_before": reg_before,
            "telemetry_after": reg_after,
            "telemetry_summary": summarize_telemetry_delta(reg_before, reg_after),
        }
        print(
            f"[{reg_name:10s}] full_layers={model_full_layers_ms:8.2f}ms | "
            f"qmm={_pct(w_qmm):5.1f}% lin_rec={_pct(w_lin_rec):5.1f}% "
            f"fa_sdpa={_pct(w_fa_sdpa):5.1f}% rms={_pct(w_rms):4.1f}% swiglu={_pct(w_swiglu):4.1f}%",
            flush=True,
        )
        # Persist partial JSON after each regime so progress survives
        partial_payload: dict[str, Any] = {
            "runtime": "mlx_lm_metal_ops",
            "import_hygiene": _IMPORT_HYGIENE,
            "hardware_specs": M1_PRO_SPECS,
            "gpu_freq_gating_note": "GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).",
            "architecture": arch_info,
            "regimes": regimes_out,
            "telemetry_before": before_all,
            "telemetry_after": reg_after,
            "telemetry_summary": summarize_telemetry_delta(before_all, reg_after),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(partial_payload, indent=2) + "\n", encoding="utf-8")

    after_all = capture_system_telemetry(_REPO_ROOT)
    payload: dict[str, Any] = {
        "runtime": "mlx_lm_metal_ops",
        "import_hygiene": _IMPORT_HYGIENE,
        "hardware_specs": M1_PRO_SPECS,
        "gpu_freq_gating_note": "GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).",
        "architecture": arch_info,
        "regimes": regimes_out,
        "runtime_comparison": _build_runtime_comparison(args.llama_json, args.mlx_json),
        "telemetry_before": before_all,
        "telemetry_after": after_all,
        "telemetry_summary": summarize_telemetry_delta(before_all, after_all),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
