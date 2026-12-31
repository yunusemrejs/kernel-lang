"""Tests for M3 rank polymorphism (`[...]`, `[..., N]`, `numel`, `batch`) and M3 kernel coverage."""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from harness.contract import load_and_validate_contract
from kernels.baselines import check_allclose, make_inputs
from lang import (
    TuneConfig,
    compile_source,
    validate_compile_diagnostics,
    validate_kernel_ir,
)

CONTRACT = load_and_validate_contract()

_GELU_POLY_SRC = """
kernel gelu_tanh_approx<T: float>(
    x: in tensor<T>[...],
    out: out tensor<T>[...],
) {
    parallel i in 0..numel(x) {
        let v = cast<f32>(x[i]);
        out[i] = cast<T>(gelu(v));
    }
}
"""

_SOFTMAX_POLY_SRC = """
kernel softmax_last_axis<T: float>(
    x: in tensor<T>[..., N],
    out: out tensor<T>[..., N],
) {
    parallel r in 0..batch(x) {
        let m = reduce_max<f32>(c in 0..N) { cast<f32>(x[r, c]) };
        let s = reduce_sum<f32>(c in 0..N) { exp(cast<f32>(x[r, c]) - m) };
        let inv_s = 1.0 / s;
        for c in 0..N {
            out[r, c] = cast<T>(exp(cast<f32>(x[r, c]) - m) * inv_s);
        }
    }
}
"""


# ---------------------------------------------------------------------------
# 1. Rank-polymorphic IR & MSL codegen
# ---------------------------------------------------------------------------


def test_rank_polymorphic_ir_and_msl_contract_valid() -> None:
    res = compile_source(_GELU_POLY_SRC, filename="gelu_poly.x")
    assert res.ok, res.diagnostics_json()
    assert res.ir is not None and res.artifact is not None
    validate_kernel_ir(res.ir.to_contract_dict())
    validate_compile_diagnostics(res.diagnostics_payload())
    assert res.ir.buffers[0]["rank_polymorphic"] is True
    assert res.ir.buffers[0]["rank"] == 1
    assert res.ir.buffers[0]["min_rank"] == 1
    assert res.ir.buffers[0]["max_rank"] == 4
    assert "x_ndim" in res.artifact.source
    assert "_numel_x" in res.artifact.source

    res_sm = compile_source(_SOFTMAX_POLY_SRC, filename="softmax_poly.x")
    assert res_sm.ok, res_sm.diagnostics_json()
    assert res_sm.ir is not None and res_sm.artifact is not None
    validate_kernel_ir(res_sm.ir.to_contract_dict())
    assert res_sm.ir.buffers[0]["rank_polymorphic"] is True
    assert res_sm.ir.buffers[0]["trailing_rank"] == 1
    assert "x_shape[x_ndim - 1]" in res_sm.artifact.source
    assert "_batch_x" in res_sm.artifact.source


# ---------------------------------------------------------------------------
# 2. Negative compile-time diagnostics for rank polymorphism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "expected_code"),
    [
        # Duplicate ellipsis
        (
            "kernel k(x: in tensor<f32>[..., ...], out: out tensor<f32>[...]) { parallel i in 0..numel(x) { out[i] = x[i]; } }",
            "KLE0113",
        ),
        # Non-leading ellipsis
        (
            "kernel k(x: in tensor<f32>[M, ...], out: out tensor<f32>[...]) { parallel i in 0..numel(x) { out[i] = x[i]; } }",
            "KLE0113",
        ),
        # Exceeds max rank 4 (ellipsis + 4 trailing dims)
        (
            "kernel k(x: in tensor<f32>[..., A, B, C, D], out: out tensor<f32>[..., A, B, C, D]) { parallel i in 0..numel(x) { out[i] = x[i]; } }",
            "KLE0104",
        ),
        # Rank-polymorphic output with no rank-polymorphic input
        (
            "kernel k(x: in tensor<f32>[N], out: out tensor<f32>[...]) { parallel i in 0..N { out[i] = x[i]; } }",
            "KLE0111",
        ),
        # Wrong index count on [...] buffer (2 indices instead of 1)
        (
            "kernel k(x: in tensor<f32>[...], out: out tensor<f32>[...]) { parallel i in 0..numel(x) { out[i] = x[0, i]; } }",
            "KLE0104",
        ),
        # Wrong index count on [..., N] buffer (1 index instead of 2)
        (
            "kernel k(x: in tensor<f32>[..., N], out: out tensor<f32>[..., N]) { parallel r in 0..batch(x) { for c in 0..N { out[r, c] = x[c]; } } }",
            "KLE0104",
        ),
        # batch() on non-polymorphic fixed-rank buffer
        (
            "kernel k(x: in tensor<f32>[M, N], out: out tensor<f32>[M, N]) { parallel r in 0..batch(x) { for c in 0..N { out[r, c] = x[r, c]; } } }",
            "KLE0113",
        ),
        # numel() on write-only output buffer
        (
            "kernel k(x: in tensor<f32>[...], out: out tensor<f32>[...]) { parallel i in 0..numel(out) { out[i] = x[i]; } }",
            "KLE0105",
        ),
        # numel() wrong arity
        (
            "kernel k(x: in tensor<f32>[...], out: out tensor<f32>[...]) { parallel i in 0..numel(x, x) { out[i] = x[i]; } }",
            "KLE0108",
        ),
    ],
)
def test_rank_polymorphism_negative_diagnostics(src: str, expected_code: str) -> None:
    res = compile_source(src, filename="poly_bad.x")
    assert not res.ok
    payload = res.diagnostics_payload()
    validate_compile_diagnostics(payload)
    codes = [d["code"] for d in payload["diagnostics"]]
    assert expected_code in codes
    diag = next(d for d in payload["diagnostics"] if d["code"] == expected_code)
    assert len(diag["fix_hints"]) >= 1


# ---------------------------------------------------------------------------
# 3. Live Metal GPU execution across 1D..4D (including T03 and T07 shapes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize(
    "shape",
    [(1,), (15,), (33,), (255,), (17, 257), (512, 4096), (2, 7, 19), (1, 2, 5, 13)],
)
def test_t03_gelu_rank_polymorphic_gpu_execution(dtype: str, shape: tuple[int, ...]) -> None:
    res = compile_source(_GELU_POLY_SRC, filename="gelu_poly.x")
    assert res.ok and res.artifact is not None
    kern = res.artifact.build_mlx_kernel()

    (x,) = make_inputs(shape, dtype=dtype, seed=13)
    launch = res.artifact.resolve_launch([x])
    out = kern(**launch)[0]
    exp = nn.gelu_approx(x.astype(mx.float32)).astype(x.dtype)
    mx.eval(out, exp)
    assert out.shape == shape
    chk = check_allclose(out, np.asarray(exp.astype(mx.float32)), dtype, CONTRACT)
    assert chk, chk.reason


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("tg_cache", [0, 4096])
@pytest.mark.parametrize(
    "shape",
    [(13,), (1, 13), (17, 257), (4, 128, 1024), (1, 2, 7, 33)],
)
def test_t07_softmax_rank_polymorphic_gpu_execution(
    dtype: str, tg_cache: int, shape: tuple[int, ...]
) -> None:
    cfg = TuneConfig(tg_size=128, unroll=4, tg_cache_elems=tg_cache)
    res = compile_source(_SOFTMAX_POLY_SRC, filename="softmax_poly.x", tune_config=cfg)
    assert res.ok and res.artifact is not None
    kern = res.artifact.build_mlx_kernel()

    (x,) = make_inputs(shape, dtype=dtype, seed=29)
    launch = res.artifact.resolve_launch([x])
    out = kern(**launch)[0]
    exp = mx.softmax(x.astype(mx.float32), axis=-1).astype(x.dtype)
    mx.eval(out, exp)
    assert out.shape == shape
    chk = check_allclose(out, np.asarray(exp.astype(mx.float32)), dtype, CONTRACT, reduction_k=shape[-1])
    assert chk, chk.reason


def test_rank_polymorphic_binary_and_row_reduction() -> None:
    add_src = """
    kernel poly_add<T: float>(a: in tensor<T>[...], b: in tensor<T>[...], out: out tensor<T>[...]) {
        parallel i in 0..numel(a) { out[i] = a[i] + b[i]; }
    }
    """
    res = compile_source(add_src, filename="poly_add.x")
    assert res.ok and res.artifact is not None
    kern = res.artifact.build_mlx_kernel()
    for shape in [(7,), (5, 11), (2, 3, 5)]:
        a, b = make_inputs(shape, shape, dtype="fp16", seed=3)
        out = kern(**res.artifact.resolve_launch([a, b]))[0]
        exp = a + b
        mx.eval(out, exp)
        assert out.shape == shape
        assert check_allclose(out, np.asarray(exp.astype(mx.float32)), "fp16", CONTRACT)

    # Leading-shape mismatch between two rank-polymorphic inputs must raise ValueError
    a2, b3 = mx.ones((3, 4), dtype=mx.float32), mx.ones((2, 3, 4), dtype=mx.float32)
    with pytest.raises(ValueError, match="leading shape mismatch"):
        res.artifact.resolve_launch([a2, b3])

    # Rank > 4 must raise ValueError
    a5 = mx.ones((1, 1, 1, 1, 1), dtype=mx.float32)
    with pytest.raises(ValueError, match="expects rank in 1..4"):
        res.artifact.resolve_launch([a5, a5])

    # Rank-polymorphic last-axis reduction [..., N] -> [...]
    red_src = """
    kernel poly_sum<T: float>(x: in tensor<T>[..., N], out: out tensor<T>[...]) {
        parallel r in 0..batch(x) {
            let s = reduce_sum<f32>(c in 0..N) { cast<f32>(x[r, c]) };
            out[r] = cast<T>(s);
        }
    }
    """
    res_r = compile_source(red_src, filename="poly_sum.x")
    assert res_r.ok and res_r.artifact is not None
    kern_r = res_r.artifact.build_mlx_kernel()
    (x3,) = make_inputs((2, 5, 19), dtype="fp32", seed=5)
    out3 = kern_r(**res_r.artifact.resolve_launch([x3]))[0]
    exp3 = mx.sum(x3, axis=-1)
    mx.eval(out3, exp3)
    assert out3.shape == (2, 5)
    assert check_allclose(out3, np.asarray(exp3), "fp32", CONTRACT)

    # 1D input to [..., N] -> [...] cannot produce 0D output
    with pytest.raises(ValueError, match="empty 0D shape"):
        res_r.artifact.resolve_launch([mx.ones((19,), dtype=mx.float32)])


# ---------------------------------------------------------------------------
# 4. Expressibility smoke tests for T08, T09, T10, T11, T12, T13
# ---------------------------------------------------------------------------


def test_t08_causal_softmax_and_t11_multi_output_and_t12_rope_compile_and_run() -> None:
    # T08: loop-dependent reduction bound 0..(i + 1)
    causal_src = """
    kernel masked_causal_softmax<T: float>(
        scores: in tensor<T>[BH, S, S],
        scale: scalar<f32>,
        probs: out tensor<T>[BH, S, S],
    ) {
        parallel (b, i) in (0..BH, 0..S) {
            let m = reduce_max<f32>(j in 0..(i + 1)) {
                cast<f32>(scores[b, i, j]) * scale
            };
            let s = reduce_sum<f32>(j in 0..(i + 1)) {
                exp(cast<f32>(scores[b, i, j]) * scale - m)
            };
            let inv_s = 1.0 / s;
            for j in 0..S {
                if j <= i {
                    probs[b, i, j] = cast<T>(exp(cast<f32>(scores[b, i, j]) * scale - m) * inv_s);
                } else {
                    probs[b, i, j] = cast<T>(0.0);
                }
            }
        }
    }
    """
    rc = compile_source(causal_src, filename="t08.x")
    assert rc.ok and rc.artifact is not None
    kc = rc.artifact.build_mlx_kernel()
    (scores,) = make_inputs((2, 17, 17), dtype="fp32", seed=1)
    scale = 1.0 / math.sqrt(64.0)
    probs = kc(**rc.artifact.resolve_launch([scores], scalars={"scale": scale}))[0]
    mask = mx.tril(mx.ones((17, 17), dtype=mx.bool_))
    exp_p = mx.softmax(mx.where(mask, scores * scale, -mx.inf), axis=-1)
    mx.eval(probs, exp_p)
    assert check_allclose(probs, np.asarray(exp_p), "fp32", CONTRACT)

    # T11: multi-output fused_residual_rmsnorm
    res_rms_src = """
    kernel fused_residual_rmsnorm<T: float>(
        x: in tensor<T>[M, D],
        residual: in tensor<T>[M, D],
        weight: in tensor<T>[D],
        eps: scalar<f32>,
        normed: out tensor<T>[M, D],
        updated_residual: out tensor<T>[M, D],
    ) {
        parallel r in 0..M {
            let sum_sq = reduce_sum<f32>(c in 0..D) {
                let v = cast<f32>(x[r, c]) + cast<f32>(residual[r, c]);
                v * v
            };
            let inv_rms = rsqrt(sum_sq / cast<f32>(D) + eps);
            for c in 0..D {
                let v = cast<f32>(x[r, c]) + cast<f32>(residual[r, c]);
                updated_residual[r, c] = cast<T>(v);
                normed[r, c] = cast<T>(v * inv_rms * cast<f32>(weight[c]));
            }
        }
    }
    """
    rr = compile_source(res_rms_src, filename="t11.x")
    assert rr.ok and rr.artifact is not None
    kr = rr.artifact.build_mlx_kernel()
    x, res_in = make_inputs((17, 257), (17, 257), dtype="fp16", seed=2)
    (w,) = make_inputs((257,), dtype="fp16", seed=3)
    normed, upd_res = kr(**rr.artifact.resolve_launch([x, res_in, w], scalars={"eps": 1e-6}))
    exp_res = x + res_in
    exp_norm = mx.fast.rms_norm(exp_res, w, 1e-6)
    mx.eval(normed, upd_res, exp_norm, exp_res)
    assert check_allclose(upd_res, np.asarray(exp_res.astype(mx.float32)), "fp16", CONTRACT)
    assert check_allclose(normed, np.asarray(exp_norm.astype(mx.float32)), "fp16", CONTRACT)

    # T12: 4D rope_neox
    rope_src = """
    kernel rope_neox<T: float>(
        x: in tensor<T>[B, H, S, D],
        cos: in tensor<T>[S, HD],
        sin: in tensor<T>[S, HD],
        offset: scalar<i32>,
        out: out tensor<T>[B, H, S, D],
    ) {
        parallel (b, h, s, k) in (0..B, 0..H, 0..S, 0..HD) {
            let x1 = cast<f32>(x[b, h, s, k]);
            let x2 = cast<f32>(x[b, h, s, k + HD]);
            let c = cast<f32>(cos[s, k]);
            let sn = cast<f32>(sin[s, k]);
            out[b, h, s, k] = cast<T>(x1 * c - x2 * sn);
            out[b, h, s, k + HD] = cast<T>(x2 * c + x1 * sn);
        }
    }
    """
    rp = compile_source(rope_src, filename="t12.x")
    assert rp.ok and rp.artifact is not None
    kp = rp.artifact.build_mlx_kernel()
    B, H, S, D = 2, 4, 17, 64
    offset = 5
    (xr,) = make_inputs((B, H, S, D), dtype="fp32", seed=4)
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, D, 2, dtype=np.float32) / D))
    pos = np.arange(S, dtype=np.float32) + float(offset)
    angles = pos[:, None] * inv_freq[None, :]
    cos_mx = mx.array(np.cos(angles), dtype=mx.float32)
    sin_mx = mx.array(np.sin(angles), dtype=mx.float32)
    out_r = kp(**rp.artifact.resolve_launch([xr, cos_mx, sin_mx], scalars={"offset": offset}))[0]
    exp_r = mx.fast.rope(xr, dims=D, traditional=False, base=10000.0, scale=1.0, offset=offset)
    mx.eval(out_r, exp_r)
    assert check_allclose(out_r, np.asarray(exp_r), "fp32", CONTRACT)
