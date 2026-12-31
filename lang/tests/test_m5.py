"""M5 unit & Metal GPU correctness tests: bit ops, unsigned types, nibble unpack, and 4-bit affine QMM."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from harness.contract import load_and_validate_contract
from kernels.baselines import check_allclose
from kernels.m5.qmm_ref import (
    QMM_ODD_SHAPES,
    QWEN_4BIT_PROJECTIONS,
    load_qwen35_9b_4bit_weight,
    make_activations,
    make_synthetic_qmm_inputs,
    mlx_qmm_reference,
)
from lang import (
    DEFAULT_QMM_TUNE_CONFIG,
    QmmTuneConfig,
    build_qmm_search_space,
    compile_file,
    compile_source,
    validate_compile_diagnostics,
    validate_kernel_ir,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
QMM_KERNEL_PATH = REPO_ROOT / "kernels" / "m5" / "qmm_4bit_affine.x"


# ---------------------------------------------------------------------------
# 1. Lexer, Parser, IR, Diagnostics tests for bit ops, u16/u32/u8, unpack ops
# ---------------------------------------------------------------------------


def test_bitwise_ops_and_hex_literals_compile_and_run_u32() -> None:
    src = """
    kernel bit_ops_u32(
        a: in tensor<u32>[N],
        b: in tensor<u32>[N],
        out: out tensor<u32>[N],
    ) {
        parallel i in 0..N {
            let x: u32 = a[i];
            let y: u32 = b[i];
            let m: u32 = ((x & 0x00FF00FF) | (y ^ 0x0F0F0F0F));
            let s: u32 = ((m >> 4) << 2) ^ (~x & 0xFF);
            let p: u32 = popcount(x);
            out[i] = s + p;
        }
    }
    """
    res = compile_source(src, filename="bit_ops_u32.x")
    assert res.ok, res.diagnostics_json()
    assert res.ir is not None and res.artifact is not None
    ir_dict = res.ir.to_contract_dict()
    validate_kernel_ir(ir_dict)
    ops = {op["op"] for op in ir_dict["body"]}
    assert {"bit_and", "bit_or", "bit_xor", "shr_u", "shl", "bit_not", "popcount"}.issubset(ops)

    rng = np.random.default_rng(7)
    a_np = rng.integers(0, 2**31, size=(257,), dtype=np.uint32)
    b_np = rng.integers(0, 2**31, size=(257,), dtype=np.uint32)
    kern = res.artifact.build_mlx_kernel()
    out = kern(**res.artifact.resolve_launch([mx.array(a_np), mx.array(b_np)]))[0]
    mx.eval(out)
    got = np.asarray(out, dtype=np.uint32)

    m = (a_np & np.uint32(0x00FF00FF)) | (b_np ^ np.uint32(0x0F0F0F0F))
    s = ((m >> np.uint32(4)) << np.uint32(2)) ^ ((~a_np) & np.uint32(0xFF))
    p = np.array([int(v).bit_count() for v in a_np], dtype=np.uint32)
    expected = s + p
    np.testing.assert_array_equal(got, expected)


def test_unsigned_u16_and_u8_and_signed_shr_s() -> None:
    src_u16 = """
    kernel bit_u16(
        a: in tensor<u16>[N],
        out: out tensor<u16>[N],
    ) {
        parallel i in 0..N {
            let v: u16 = a[i];
            let lo: u16 = v & 0x00FF;
            let hi: u16 = (v >> 8) & 0x00FF;
            out[i] = (lo << 8) | hi;
        }
    }
    """
    res16 = compile_source(src_u16, filename="bit_u16.x")
    assert res16.ok, res16.diagnostics_json()
    assert res16.ir is not None and res16.artifact is not None
    validate_kernel_ir(res16.ir.to_contract_dict())

    a16 = np.array([0x1234, 0xABCD, 0x00FF, 0xFF00, 0x0001, 0x8000, 0xDEAD], dtype=np.uint16)
    out16 = res16.artifact.build_mlx_kernel()(**res16.artifact.resolve_launch([mx.array(a16)]))[0]
    mx.eval(out16)
    exp16 = ((a16 & np.uint16(0x00FF)) << np.uint16(8)) | ((a16 >> np.uint16(8)) & np.uint16(0x00FF))
    np.testing.assert_array_equal(np.asarray(out16, dtype=np.uint16), exp16)

    src_i32 = """
    kernel arith_shr(
        a: in tensor<i32>[N],
        out: out tensor<i32>[N],
    ) {
        parallel i in 0..N {
            out[i] = a[i] >> 2;
        }
    }
    """
    res_s = compile_source(src_i32, filename="arith_shr.x")
    assert res_s.ok, res_s.diagnostics_json()
    assert res_s.ir is not None and res_s.artifact is not None
    assert any(op["op"] == "shr_s" for op in res_s.ir.to_contract_dict()["body"])
    a_i32 = np.array([-16, -5, -1, 0, 7, 1024], dtype=np.int32)
    out_i32 = res_s.artifact.build_mlx_kernel()(**res_s.artifact.resolve_launch([mx.array(a_i32)]))[0]
    mx.eval(out_i32)
    np.testing.assert_array_equal(np.asarray(out_i32, dtype=np.int32), a_i32 >> np.int32(2))


def test_bitwise_precedence_with_comparisons() -> None:
    src = """
    kernel bit_prec(
        a: in tensor<u32>[N],
        out: out tensor<u32>[N],
    ) {
        parallel i in 0..N {
            if a[i] & 0xF == 0 {
                out[i] = 1;
            } else {
                out[i] = 0;
            }
        }
    }
    """
    res = compile_source(src, filename="bit_prec.x")
    assert res.ok, res.diagnostics_json()
    assert res.artifact is not None
    a = np.array([0, 1, 15, 16, 32, 33], dtype=np.uint32)
    out = res.artifact.build_mlx_kernel()(**res.artifact.resolve_launch([mx.array(a)]))[0]
    mx.eval(out)
    np.testing.assert_array_equal(np.asarray(out, dtype=np.uint32), ((a & 0xF) == 0).astype(np.uint32))


def test_m5_diagnostics_reject_invalid_bit_and_qmm_constructs() -> None:
    # 1. Bitwise & on float
    r1 = compile_source(
        """
        kernel bad_bit(a: in tensor<f32>[N], out: out tensor<f32>[N]) {
            parallel i in 0..N { out[i] = a[i] & a[i]; }
        }
        """,
        filename="bad_bit.x",
    )
    assert not r1.ok
    validate_compile_diagnostics(r1.diagnostics_payload())
    assert any(d.code == "KLE0106" for d in r1.diagnostics.items)

    # 2. Bitwise ~ on float
    r2 = compile_source(
        """
        kernel bad_not(a: in tensor<f32>[N], out: out tensor<f32>[N]) {
            parallel i in 0..N { out[i] = ~a[i]; }
        }
        """,
        filename="bad_not.x",
    )
    assert not r2.ok
    assert any(d.code == "KLE0106" for d in r2.diagnostics.items)

    # 3. Malformed hex literal 0x
    r3 = compile_source(
        """
        kernel bad_hex(a: in tensor<u32>[N], out: out tensor<u32>[N]) {
            parallel i in 0..N { out[i] = a[i] & 0x; }
        }
        """,
        filename="bad_hex.x",
    )
    assert not r3.ok
    assert any(d.code == "KLE0002" for d in r3.diagnostics.items)

    # 4. Invalid unpack_bits width (5 not in {2,3,4,8})
    r4 = compile_source(
        """
        kernel bad_bits(a: in tensor<u32>[N], out: out tensor<u32>[N]) {
            parallel i in 0..N { out[i] = unpack_bits(a[i], 0, 5); }
        }
        """,
        filename="bad_bits.x",
    )
    assert not r4.ok
    assert any(d.code == "KLE0106" for d in r4.diagnostics.items)

    # 5. Low-precision accumulator rejected in QMM (KLE0109)
    r5 = compile_source(
        """
        kernel bad_qmm_acc<T: float>(
            x: in tensor<T>[M, K],
            w: in tensor<u32>[N, Kp],
            s: in tensor<T>[N, Kg],
            b: in tensor<T>[N, Kg],
            y: out tensor<T>[M, N],
        ) {
            parallel (bm, bn) in (tile(0..M, 64), tile(0..N, 64)) {
                shared sa: tensor<f16>[64, 32];
                shared sb: tensor<f16>[32, 64];
                let acc = tile_zeros<f16>(64, 64);
                for kt in tile(0..K, 32) {
                    tile_load(sa, x, bm, kt, 64, 32, M, K, 0.0);
                    tile_dequant_q4(sb, w, s, b, bn, kt, 64, 32, N, K, 64);
                    barrier();
                    gemm_tile(sa, sb, acc);
                    barrier();
                }
                tile_store(y, acc, bm, bn, 64, 64, M, N);
            }
        }
        """,
        filename="bad_qmm_acc.x",
    )
    assert not r5.ok
    assert any(d.code == "KLE0109" for d in r5.diagnostics.items)

    # 6. Invalid group_size rejected in tile_dequant_q4 (KLE0114)
    r6 = compile_source(
        """
        kernel bad_qmm_gs<T: float>(
            x: in tensor<T>[M, K],
            w: in tensor<u32>[N, Kp],
            s: in tensor<T>[N, Kg],
            b: in tensor<T>[N, Kg],
            y: out tensor<T>[M, N],
        ) {
            parallel (bm, bn) in (tile(0..M, 64), tile(0..N, 64)) {
                shared sa: tensor<f16>[64, 32];
                shared sb: tensor<f16>[32, 64];
                let acc = tile_zeros<f32>(64, 64);
                for kt in tile(0..K, 32) {
                    tile_load(sa, x, bm, kt, 64, 32, M, K, 0.0);
                    tile_dequant_q4(sb, w, s, b, bn, kt, 64, 32, N, K, 48);
                    barrier();
                    gemm_tile(sa, sb, acc);
                    barrier();
                }
                tile_store(y, acc, bm, bn, 64, 64, M, N);
            }
        }
        """,
        filename="bad_qmm_gs.x",
    )
    assert not r6.ok
    assert any(d.code == "KLE0114" for d in r6.diagnostics.items)


# ---------------------------------------------------------------------------
# 2. T14 (q4_group_dequant) & T15 (q4_group_matvec) language unblock GPU tests
# ---------------------------------------------------------------------------


def test_t14_nibble_unpack_and_affine_dequant_gpu() -> None:
    """Verify unpack_u4 + dequant_affine against mx.dequantize(..., group_size=64, bits=4)."""
    src = """
    kernel q4_dequant_row<T: float>(
        w_packed: in tensor<u32>[M, K_packed],
        scales: in tensor<T>[M, K_groups],
        biases: in tensor<T>[M, K_groups],
        ref_shape: in tensor<T>[M, K],
        w_out: out tensor<T>[M, K],
    ) {
        parallel (r, c) in (0..M, 0..K) {
            let word: u32 = w_packed[r, c >> 3];
            let q: u32 = unpack_u4(word, c & 7);
            let g: u32 = c >> 6;
            let val: f32 = dequant_affine(q, scales[r, g], biases[r, g]);
            w_out[r, c] = cast<T>(val);
        }
    }
    """
    res = compile_source(src, filename="t14_dequant.x")
    assert res.ok, res.diagnostics_json()
    assert res.ir is not None and res.artifact is not None
    ir_dict = res.ir.to_contract_dict()
    validate_kernel_ir(ir_dict)
    ops = {op["op"] for op in ir_dict["body"]}
    assert {"unpack_bits", "dequant_affine", "shr_u", "bit_and"}.issubset(ops)

    kern = res.artifact.build_mlx_kernel()
    for m, k in ((1, 64), (7, 128), (33, 256)):
        _, w_p, sc, bi = make_synthetic_qmm_inputs(1, m, k, dtype="bf16", seed=10 + m)
        ref = mx.dequantize(w_p, sc, bi, group_size=64, bits=4, mode="affine")
        mx.eval(ref)
        dummy = mx.zeros((m, k), dtype=mx.bfloat16)
        out = kern(**res.artifact.resolve_launch([w_p, sc, bi, dummy]))[0]
        mx.eval(out)
        np.testing.assert_allclose(
            np.asarray(out.astype(mx.float32)),
            np.asarray(ref.astype(mx.float32)),
            rtol=1e-3,
            atol=1e-3,
        )


def test_t15_q4_group_matvec_in_kernel_lang_gpu() -> None:
    """Verify a T15-style 4-bit matvec written directly with bit ops + unpack_u4 + dequant_affine."""
    src = """
    kernel q4_matvec<T: float>(
        x: in tensor<T>[M, K],
        w_packed: in tensor<u32>[N, K_packed],
        scales: in tensor<T>[N, K_groups],
        biases: in tensor<T>[N, K_groups],
        y: out tensor<T>[M, N],
    ) {
        parallel (m, n) in (0..M, 0..N) {
            let acc: f32 = reduce_sum<f32>(k in 0..K) {
                let word: u32 = w_packed[n, k >> 3];
                let q: u32 = unpack_u4(word, k & 7);
                let g: u32 = k >> 6;
                let w: f32 = dequant_affine(q, scales[n, g], biases[n, g]);
                cast<f32>(x[m, k]) * w
            };
            y[m, n] = cast<T>(acc);
        }
    }
    """
    res = compile_source(src, filename="t15_matvec.x")
    assert res.ok, res.diagnostics_json()
    assert res.ir is not None and res.artifact is not None
    validate_kernel_ir(res.ir.to_contract_dict())

    contract = load_and_validate_contract()
    kern = res.artifact.build_mlx_kernel()
    for n, k in ((7, 128), (33, 256), (129, 512)):
        x, w_p, sc, bi = make_synthetic_qmm_inputs(1, n, k, dtype="bf16", seed=40 + n)
        ref = mlx_qmm_reference(x, w_p, sc, bi)
        out = kern(**res.artifact.resolve_launch([x, w_p, sc, bi]))[0]
        mx.eval(out, ref)
        chk = check_allclose(out, np.asarray(ref.astype(mx.float32)), "bf16", contract, reduction_k=k)
        assert chk.passed, f"T15 matvec failed on (1,{n},{k}): {chk}"


# ---------------------------------------------------------------------------
# 3. M5 4-bit Affine Quantized Matmul (kernels/m5/qmm_4bit_affine.x) GPU tests
# ---------------------------------------------------------------------------


def test_qmm_kernel_compiles_and_validates_ir() -> None:
    res = compile_file(QMM_KERNEL_PATH)
    assert res.ok, res.diagnostics_json()
    assert res.ir is not None and res.artifact is not None
    assert res.ir.kind == "qmm"
    ir_dict = res.ir.to_contract_dict()
    validate_kernel_ir(ir_dict)
    ops = {op["op"] for op in ir_dict["body"]}
    assert {"tg_alloc", "packed_load_u4", "group_scale_load", "group_bias_load", "unpack_bits", "dequant_affine", "gemm_tile"}.issubset(ops)
    space = build_qmm_search_space("bf16")
    assert len(space) >= 8
    for cfg in space:
        assert cfg.fits_apple7_sram("bf16")


@pytest.mark.parametrize("tg_dtype", ["half", "float"])
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_qmm_odd_and_small_shapes_gpu(dtype: str, tg_dtype: str) -> None:
    contract = load_and_validate_contract()
    cfg = QmmTuneConfig(
        bm=64, bn=64, bk=32, wm=2, wn=2, pad_a=8, pad_b=8, swizzle=4, vec_w=2, prefetch=True, tg_dtype=tg_dtype
    )
    res = compile_file(QMM_KERNEL_PATH, qmm_config=cfg)
    assert res.ok and res.artifact is not None
    kern = res.artifact.build_mlx_kernel()

    for idx, (m, n, k) in enumerate(QMM_ODD_SHAPES):
        x, w_p, sc, bi = make_synthetic_qmm_inputs(m, n, k, dtype=dtype, seed=100 + idx)
        ref = mlx_qmm_reference(x, w_p, sc, bi)
        out = kern(**res.artifact.resolve_launch([x, w_p, sc, bi]))[0]
        mx.eval(out, ref)
        chk = check_allclose(out, np.asarray(ref.astype(mx.float32)), dtype, contract, reduction_k=k)
        assert chk.passed, f"QMM odd shape ({m},{n},{k}) {dtype}/{tg_dtype} failed: {chk}"


def test_qmm_real_qwen35_9b_weights_correctness_gpu() -> None:
    """Verify kernels/m5/qmm_4bit_affine.x against mx.quantized_matmul on all 4 real Qwen3.5-9B projections."""
    contract = load_and_validate_contract()
    res = compile_file(QMM_KERNEL_PATH, qmm_config=DEFAULT_QMM_TUNE_CONFIG)
    assert res.ok and res.artifact is not None
    kern = res.artifact.build_mlx_kernel()

    for proj, _, _, _ in QWEN_4BIT_PROJECTIONS:
        wt = load_qwen35_9b_4bit_weight(proj)
        for m in (1, 65, 512):
            x = make_activations(m, wt["K"], dtype="bf16", seed=200 + m)
            ref = mlx_qmm_reference(x, wt["w_packed"], wt["scales"], wt["biases"])
            out = kern(**res.artifact.resolve_launch([x, wt["w_packed"], wt["scales"], wt["biases"]]))[0]
            mx.eval(out, ref)
            chk = check_allclose(
                out,
                np.asarray(ref.astype(mx.float32)),
                "bf16",
                contract,
                reduction_k=wt["K"],
            )
            assert chk.passed, f"Qwen3.5-9B {proj} M={m} failed: {chk}"


def test_u8_bitwise_and_unpack_bits_widths_and_qmm_fp32_and_sram_cap() -> None:
    """Test u8 bitwise ops, unpack_bits(bits=2/4/8), fp32 QMM fallback, and Apple7 32 KB SRAM guard."""
    src_u8 = """
    kernel u8_bits(a: in tensor<u8>[N], out: out tensor<u8>[N]) {
        parallel i in 0..N {
            let v: u8 = a[i];
            out[i] = ((v & 0x0F) << 4) | ((v >> 4) & 0x0F);
        }
    }
    """
    r_u8 = compile_source(src_u8, filename="u8_bits.x")
    assert r_u8.ok and r_u8.artifact is not None
    a8 = np.array([0x12, 0xAB, 0x0F, 0xF0, 0x3C], dtype=np.uint8)
    o8 = r_u8.artifact.build_mlx_kernel()(**r_u8.artifact.resolve_launch([mx.array(a8)]))[0]
    mx.eval(o8)
    np.testing.assert_array_equal(np.asarray(o8, dtype=np.uint8), ((a8 & 0x0F) << 4) | ((a8 >> 4) & 0x0F))

    src_ub = """
    kernel unpack_multi(w: in tensor<u32>[N], out2: out tensor<u32>[N], out8: out tensor<u32>[N]) {
        parallel i in 0..N {
            out2[i] = unpack_bits(w[i], 3, 2);
            out8[i] = unpack_bits(w[i], 2, 8);
        }
    }
    """
    r_ub = compile_source(src_ub, filename="unpack_multi.x")
    assert r_ub.ok and r_ub.artifact is not None
    w_arr = np.array([0x12345678, 0xABCDEF01], dtype=np.uint32)
    o2, o8w = r_ub.artifact.build_mlx_kernel()(**r_ub.artifact.resolve_launch([mx.array(w_arr)]))
    mx.eval(o2, o8w)
    np.testing.assert_array_equal(np.asarray(o2, dtype=np.uint32), (w_arr >> np.uint32(6)) & np.uint32(0x3))
    np.testing.assert_array_equal(np.asarray(o8w, dtype=np.uint32), (w_arr >> np.uint32(16)) & np.uint32(0xFF))

    # fp32 QMM automatically uses float TG traits
    contract = load_and_validate_contract()
    r_qmm = compile_file(QMM_KERNEL_PATH, qmm_config=DEFAULT_QMM_TUNE_CONFIG)
    assert r_qmm.ok and r_qmm.artifact is not None
    kern = r_qmm.artifact.build_mlx_kernel()
    x32, w32, s32, b32 = make_synthetic_qmm_inputs(17, 33, 128, dtype="fp32", seed=77)
    ref32 = mlx_qmm_reference(x32, w32, s32, b32)
    out32 = kern(**r_qmm.artifact.resolve_launch([x32, w32, s32, b32]))[0]
    mx.eval(out32, ref32)
    chk32 = check_allclose(out32, np.asarray(ref32, dtype=np.float32), "fp32", contract, reduction_k=128)
    assert chk32.passed, f"fp32 QMM failed: {chk32}"

    # Oversized QmmTuneConfig rejected for exceeding Apple7 32 KB TG SRAM
    oversized = QmmTuneConfig(bm=128, bn=128, bk=64, wm=4, wn=4, tg_dtype="half")
    assert not oversized.fits_apple7_sram("bf16")
    with pytest.raises(ValueError, match="32 KB"):
        oversized.validate("bf16")

