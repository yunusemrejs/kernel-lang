"""M4 unit and GPU integration tests: 2D blocked tiles, simdgroup_matrix MMA, double buffering, and GEMM autotuner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from harness.contract import load_and_validate_contract
from harness.memory import MemorySnapshot, classify_memory_pressure
from kernels.baselines import check_allclose
from kernels.m4.gemm_ref import (
    CONTRACT_ODD_SHAPES,
    correctness_reference,
    load_qwen35_9b_projections,
    make_gemm_inputs,
)
from lang import (
    DEFAULT_GEMM_TUNE_CONFIG,
    GemmTuneConfig,
    build_gemm_search_space,
    compile_file,
    compile_source,
    validate_compile_diagnostics,
    validate_kernel_ir,
)
from lang.autotuner_m4 import (
    GemmConfigEval,
    autotune_gemm,
    compare_gemm_autotuner_vs_grid,
    evaluate_gemm_exhaustive_grid,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONTRACT = load_and_validate_contract()


def _mock_mem(free_pct: float = 70.0, swap_used: float = 1000.0) -> MemorySnapshot:
    return MemorySnapshot(
        memory_pressure_free_pct=free_pct,
        memory_pressure_level=classify_memory_pressure(free_pct),
        swap_total_mb=4096.0,
        swap_used_mb=swap_used,
        swap_free_mb=4096.0 - swap_used,
        timestamp_utc="2027-01-01T00:00:00Z",
        pressure_source="mock",
    )


# ---------------------------------------------------------------------------
# 1. Parser, IR, Contract v0.2 Validation, and MSL Codegen Tests
# ---------------------------------------------------------------------------


def test_m4_gemm_ir_and_msl_emit_all_contract_v02_ops() -> None:
    res = compile_file(REPO_ROOT / "kernels/m4/gemm.x")
    assert res.ok, res.diagnostics_json()
    assert res.ir is not None and res.artifact is not None
    assert res.ir.kind == "gemm"

    ir_dict = res.ir.to_contract_dict()
    validate_kernel_ir(ir_dict)
    ops = [op["op"] for op in ir_dict["body"]]
    for expected in (
        "tg_alloc",
        "tile_zeros",
        "tile_load",
        "tg_barrier",
        "simdgroup_load",
        "simdgroup_mma",
        "gemm_tile",
        "simdgroup_store",
        "tile_store",
    ):
        assert expected in ops, f"Missing Contract v0.2 IR op {expected!r}"

    assert "#include <metal_simdgroup_matrix>" in res.artifact.header
    assert "metal::simdgroup_float8x8" in res.artifact.source
    assert "metal::simdgroup_load" in res.artifact.source
    assert "metal::simdgroup_multiply_accumulate" in res.artifact.source
    assert "metal::simdgroup_store" in res.artifact.source


def test_m4_double_buffered_gemm_ir_and_codegen() -> None:
    res = compile_file(REPO_ROOT / "kernels/m4/gemm_double_buf.x")
    assert res.ok, res.diagnostics_json()
    assert res.ir is not None and res.artifact is not None
    assert res.ir.gemm_meta is not None
    assert res.ir.gemm_meta["double_buffered"] is True
    assert res.artifact.gemm_config is not None
    assert res.artifact.gemm_config.double_buffer is True
    # Double-buffered K-loop uses `_next_kt` and `1u - _cbuf`
    assert "const uint _wbuf = 1u - _cbuf;" in res.artifact.source


def test_m4_explicit_simdgroup_matrix_ir_and_codegen() -> None:
    res = compile_file(REPO_ROOT / "kernels/m4/gemm_simdgroup_explicit.x")
    assert res.ok, res.diagnostics_json()
    assert res.ir is not None and res.artifact is not None
    assert res.ir.kind == "simdgroup"

    ir_dict = res.ir.to_contract_dict()
    validate_kernel_ir(ir_dict)
    ops = [op["op"] for op in ir_dict["body"]]
    assert "simdgroup_load" in ops
    assert "simdgroup_mma" in ops
    assert "simdgroup_store" in ops
    assert "metal::simdgroup_multiply_accumulate" in res.artifact.source
    assert "metal::simdgroup_load" in res.artifact.source
    assert "metal::simdgroup_store" in res.artifact.source


def test_m4_simdgroup_multiply_accumulate_alias_parses_and_lowers() -> None:
    src = """
    kernel sg_alias<T: float>(
        a: in tensor<T>[M, K],
        b: in tensor<T>[K, N],
        c: out tensor<T>[M, N],
    ) {
        parallel (bm, bn) in (tile(0..M, 8), tile(0..N, 8)) {
            shared sa: tensor<f32>[8, 8];
            shared sb: tensor<f32>[8, 8];
            shared sc: tensor<f32>[8, 8];
            let acc = simdgroup_zeros<f32, 8, 8>();
            for kt in tile(0..K, 8) {
                tile_load(sa, a, bm, kt, 8, 8, M, K, 0.0);
                tile_load(sb, b, kt, bn, 8, 8, K, N, 0.0);
                barrier();
                let fa = simdgroup_load<f32, 8, 8>(sa, 0, 0, 8, false);
                let fb = simdgroup_load<f32, 8, 8>(sb, 0, 0, 8, false);
                simdgroup_multiply_accumulate(acc, fa, fb, acc);
                barrier();
            }
            simdgroup_store(acc, sc, 0, 0, 8);
            barrier();
            tile_store(c, sc, bm, bn, 8, 8, M, N);
        }
    }
    """
    res = compile_source(src, filename="sg_alias.x")
    assert res.ok, res.diagnostics_json()
    assert res.ir is not None and res.artifact is not None
    assert any(op["op"] == "simdgroup_mma" for op in res.ir.to_contract_dict()["body"])


# ---------------------------------------------------------------------------
# 2. Negative Diagnostics & Apple7 32 KB Threadgroup SRAM Enforcement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "expected_code"),
    [
        # FP16 accumulator forbidden in tile_zeros (Contract v0.2 requires FP32 accumulation)
        (
            """kernel bad(a: in tensor<f16>[M, K], b: in tensor<f16>[K, N], c: out tensor<f16>[M, N]) {
                parallel (bm, bn) in (tile(0..M, 32), tile(0..N, 32)) {
                    shared sa: tensor<f16>[32, 16];
                    shared sb: tensor<f16>[16, 32];
                    let acc = tile_zeros<f16>(32, 32);
                    gemm_tile(sa, sb, acc);
                    tile_store(c, acc, bm, bn, 32, 32, M, N);
                }
            }""",
            "KLE0109",
        ),
        # BF16 accumulator forbidden in tile_zeros
        (
            """kernel bad(a: in tensor<bf16>[M, K], b: in tensor<bf16>[K, N], c: out tensor<bf16>[M, N]) {
                parallel (bm, bn) in (tile(0..M, 32), tile(0..N, 32)) {
                    shared sa: tensor<bf16>[32, 16];
                    shared sb: tensor<bf16>[16, 32];
                    let acc = tile_zeros<bf16>(32, 32);
                    gemm_tile(sa, sb, acc);
                    tile_store(c, acc, bm, bn, 32, 32, M, N);
                }
            }""",
            "KLE0109",
        ),
        # Low-precision accumulator forbidden in explicit simdgroup_mma
        (
            """kernel bad(a: in tensor<f16>[M, K], b: in tensor<f16>[K, N], c: out tensor<f16>[M, N]) {
                parallel (bm, bn) in (tile(0..M, 8), tile(0..N, 8)) {
                    shared sa: tensor<f16>[8, 8];
                    shared sb: tensor<f16>[8, 8];
                    shared sc: tensor<f16>[8, 8];
                    let acc = simdgroup_zeros<f16, 8, 8>();
                    let fa = simdgroup_load<f16, 8, 8>(sa, 0, 0, 8);
                    let fb = simdgroup_load<f16, 8, 8>(sb, 0, 0, 8);
                    simdgroup_mma(acc, fa, fb);
                    simdgroup_store(acc, sc, 0, 0, 8);
                    tile_store(c, sc, bm, bn, 8, 8, M, N);
                }
            }""",
            "KLE0109",
        ),
        # Apple7 32 KB threadgroup SRAM overflow via oversized 2D double-buffered shared tiles
        (
            """kernel bad(a: in tensor<f32>[M, K], b: in tensor<f32>[K, N], c: out tensor<f32>[M, N]) {
                parallel (bm, bn) in (tile(0..M, 64), tile(0..N, 64)) {
                    shared sa: tensor<f32>[2, 64, 64];
                    shared sb: tensor<f32>[2, 64, 64];
                    let acc = tile_zeros<f32>(64, 64);
                    gemm_tile(sa, sb, acc);
                    tile_store(c, acc, bm, bn, 64, 64, M, N);
                }
            }""",
            "KLE0112",
        ),
        # 3D shared buffer with leading dim != 2
        (
            """kernel bad(a: in tensor<f16>[M, K], b: in tensor<f16>[K, N], c: out tensor<f16>[M, N]) {
                parallel (bm, bn) in (tile(0..M, 32), tile(0..N, 32)) {
                    shared sa: tensor<f16>[3, 32, 16];
                    shared sb: tensor<f16>[16, 32];
                    let acc = tile_zeros<f32>(32, 32);
                    gemm_tile(sa, sb, acc);
                    tile_store(c, acc, bm, bn, 32, 32, M, N);
                }
            }""",
            "KLE0112",
        ),
        # Non-8x8 simdgroup_zeros rejected
        (
            """kernel bad(a: in tensor<f32>[M, K], b: in tensor<f32>[K, N], c: out tensor<f32>[M, N]) {
                parallel (bm, bn) in (tile(0..M, 16), tile(0..N, 16)) {
                    shared sc: tensor<f32>[16, 16];
                    let acc = simdgroup_zeros<f32, 16, 16>();
                    tile_store(c, sc, bm, bn, 16, 16, M, N);
                }
            }""",
            "KLE0114",
        ),
        # Non-multiple-of-8 tile_zeros rejected
        (
            """kernel bad(a: in tensor<f16>[M, K], b: in tensor<f16>[K, N], c: out tensor<f16>[M, N]) {
                parallel (bm, bn) in (tile(0..M, 12), tile(0..N, 12)) {
                    shared sa: tensor<f16>[12, 8];
                    shared sb: tensor<f16>[8, 12];
                    let acc = tile_zeros<f32>(12, 12);
                    gemm_tile(sa, sb, acc);
                    tile_store(c, acc, bm, bn, 12, 12, M, N);
                }
            }""",
            "KLE0114",
        ),
        # Mismatched inner K between sa and sb in gemm_tile
        (
            """kernel bad(a: in tensor<f16>[M, K], b: in tensor<f16>[K, N], c: out tensor<f16>[M, N]) {
                parallel (bm, bn) in (tile(0..M, 32), tile(0..N, 32)) {
                    shared sa: tensor<f16>[32, 16];
                    shared sb: tensor<f16>[32, 32];
                    let acc = tile_zeros<f32>(32, 32);
                    gemm_tile(sa, sb, acc);
                    tile_store(c, acc, bm, bn, 32, 32, M, N);
                }
            }""",
            "KLE0114",
        ),
        # Writing to read-only input buffer via 2D tile_store
        (
            """kernel bad(a: in tensor<f16>[M, K], b: in tensor<f16>[K, N], c: out tensor<f16>[M, N]) {
                parallel (bm, bn) in (tile(0..M, 32), tile(0..N, 32)) {
                    shared sa: tensor<f16>[32, 16];
                    shared sb: tensor<f16>[16, 32];
                    let acc = tile_zeros<f32>(32, 32);
                    gemm_tile(sa, sb, acc);
                    tile_store(a, acc, bm, bn, 32, 32, M, N);
                    tile_store(c, acc, bm, bn, 32, 32, M, N);
                }
            }""",
            "KLE0105",
        ),
    ],
)
def test_m4_negative_diagnostics(src: str, expected_code: str) -> None:
    res = compile_source(src, filename="m4_bad.x")
    assert not res.ok
    payload = res.diagnostics_payload()
    validate_compile_diagnostics(payload)
    assert any(d["code"] == expected_code for d in payload["diagnostics"]), payload


def test_m4_gemm_tune_config_enforces_32kb_sram_limit() -> None:
    # 64x64x32 double-buffered in bf16 with fp32 TG promotion = 2*(64*36 + 32*68)*4 = 35,840 B > 32,768 B
    oversized_bf16 = GemmTuneConfig(bm=64, bn=64, bk=32, wm=4, wn=2, double_buffer=True, bf16_tg_fp32=True)
    assert oversized_bf16.fits_apple7_sram("fp16") is True
    assert oversized_bf16.fits_apple7_sram("bf16") is False
    with pytest.raises(ValueError, match="32 KB"):
        oversized_bf16.validate("bf16")

    # Every config in build_gemm_search_space must fit strictly in Apple7 32 KB SRAM
    for dt in ("fp16", "bf16"):
        space = build_gemm_search_space(dt)
        assert 12 <= len(space) <= 32, f"{dt} space size {len(space)} out of expected 12..32 range"
        assert DEFAULT_GEMM_TUNE_CONFIG in space
        for cfg in space:
            cfg.validate(dt)
            assert cfg.sram_bytes(dt) <= 32768


# ---------------------------------------------------------------------------
# 3. GPU Correctness Tests: Odd/Small Shapes, Double Buffering, BF16 Modes, Explicit 8x8 MMA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("shape", CONTRACT_ODD_SHAPES)
@pytest.mark.parametrize("double_buf", [False, True])
def test_m4_gemm_correctness_odd_and_contract_shapes(
    dtype: str, shape: tuple[int, int, int], double_buf: bool
) -> None:
    m, n, k = shape
    cfg = GemmTuneConfig(bm=32, bn=32, bk=16, wm=2, wn=2, double_buffer=double_buf, swizzle=4)
    res = compile_file(REPO_ROOT / "kernels/m4/gemm.x", gemm_config=cfg)
    assert res.ok and res.artifact is not None
    kern = res.artifact.build_mlx_kernel()

    a, b = make_gemm_inputs(m, n, k, dtype=dtype, seed=17)
    out = kern(**res.artifact.resolve_launch([a, b]))[0]
    ref = correctness_reference(a, b)
    mx.eval(out, ref)
    chk = check_allclose(out, np.asarray(ref.astype(mx.float32)), dtype, CONTRACT, reduction_k=k)
    assert chk, f"{dtype} {shape} db={double_buf}: {chk.reason}"


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("shape", [(1, 1, 1), (7, 13, 31), (33, 65, 127), (64, 64, 64)])
def test_m4_explicit_simdgroup_8x8_gpu_correctness(dtype: str, shape: tuple[int, int, int]) -> None:
    m, n, k = shape
    res = compile_file(REPO_ROOT / "kernels/m4/gemm_simdgroup_explicit.x")
    assert res.ok and res.artifact is not None
    kern = res.artifact.build_mlx_kernel()

    a, b = make_gemm_inputs(m, n, k, dtype=dtype, seed=31)
    out = kern(**res.artifact.resolve_launch([a, b]))[0]
    ref = correctness_reference(a, b)
    mx.eval(out, ref)
    chk = check_allclose(out, np.asarray(ref.astype(mx.float32)), dtype, CONTRACT, reduction_k=k)
    assert chk, f"explicit sg {dtype} {shape}: {chk.reason}"


@pytest.mark.parametrize("bf16_tg_fp32", [True, False])
def test_m4_bf16_both_tg_fp32_and_native_bfloat8x8_correctness(bf16_tg_fp32: bool) -> None:
    """Verify both bf16->fp32 TG promotion (fast on Apple7) and native simdgroup_bfloat8x8 produce accurate results."""
    cfg = GemmTuneConfig(bm=32, bn=32, bk=16, wm=2, wn=2, double_buffer=False, swizzle=1, bf16_tg_fp32=bf16_tg_fp32)
    res = compile_file(REPO_ROOT / "kernels/m4/gemm.x", gemm_config=cfg)
    assert res.ok and res.artifact is not None
    kern = res.artifact.build_mlx_kernel()

    for m, n, k in [(7, 13, 31), (64, 64, 128), (1, 256, 256)]:
        a, b = make_gemm_inputs(m, n, k, dtype="bf16", seed=41)
        out = kern(**res.artifact.resolve_launch([a, b]))[0]
        ref = correctness_reference(a, b)
        mx.eval(out, ref)
        chk = check_allclose(out, np.asarray(ref.astype(mx.float32)), "bf16", CONTRACT, reduction_k=k)
        assert chk, f"bf16_tg_fp32={bf16_tg_fp32} ({m},{n},{k}): {chk.reason}"


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("split_m1", [True, False])
def test_m4_matvec_m1_both_fast_and_tiled_paths(dtype: str, split_m1: bool) -> None:
    cfg = GemmTuneConfig(bm=64, bn=64, bk=16, wm=4, wn=2, double_buffer=True, swizzle=4, split_m1=split_m1)
    res = compile_file(REPO_ROOT / "kernels/m4/gemm.x", gemm_config=cfg)
    assert res.ok and res.artifact is not None
    kern = res.artifact.build_mlx_kernel()

    a, b = make_gemm_inputs(1, 512, 512, dtype=dtype, seed=55)
    out = kern(**res.artifact.resolve_launch([a, b]))[0]
    ref = correctness_reference(a, b)
    mx.eval(out, ref)
    chk = check_allclose(out, np.asarray(ref.astype(mx.float32)), dtype, CONTRACT, reduction_k=512)
    assert chk, f"M=1 {dtype} split_m1={split_m1}: {chk.reason}"


def test_m4_qwen35_9b_config_projections() -> None:
    projs = load_qwen35_9b_projections()
    assert projs["qkv"] == (4096, 8192)
    assert projs["ffn_gate_up"] == (4096, 12288)
    assert projs["ffn_down"] == (12288, 4096)


# ---------------------------------------------------------------------------
# 4. GEMM Autotuner Unit Test (Deterministic Mock)
# ---------------------------------------------------------------------------


def test_m4_gemm_autotuner_finds_optimum_with_fewer_evals_than_grid() -> None:
    space = build_gemm_search_space("fp16")
    # Pick a synthetic optimum inside the space (64x64x32, 2x2, sb)
    target = next(c for c in space if c.bm == 64 and c.bn == 64 and c.bk == 32 and c.wm == 2 and c.wn == 2 and not c.double_buffer)

    def _latency_ms(cfg: GemmTuneConfig) -> float:
        base = 12.0
        if (cfg.bm, cfg.bn, cfg.wm, cfg.wn) == (64, 64, 2, 2):
            base = 9.0
        elif (cfg.bm, cfg.bn) in ((64, 128), (128, 64)):
            base = 9.5
        elif (cfg.bm, cfg.bn) == (64, 64):
            base = 9.8
        if cfg.bk == 32:
            base -= 0.4
        if cfg.double_buffer:
            base += 0.25
        if cfg == DEFAULT_GEMM_TUNE_CONFIG:
            base = 14.5
        if cfg == target:
            base = 8.4
        return base

    def _eval(cfg: GemmTuneConfig, w: int, tr: int, it: int) -> GemmConfigEval:
        ms = _latency_ms(cfg)
        return GemmConfigEval(
            config=cfg,
            median_ms=ms,
            mean_ms=ms,
            std_ms=0.01,
            trials_ms=(ms,) * tr,
            tflops=34.36 / ms,
            mfu_pct=(34.36 / ms) / 5.3 * 100.0,
            gb_s=10.0,
            bfu_pct=5.0,
            correctness_passed=True,
            max_abs_err=0.0,
            thermal_state="nominal",
        )

    at = autotune_gemm(
        _eval,
        space,
        memory_probe_fn=_mock_mem,
        heavy_processes_fn=lambda: [],
    )
    gr = evaluate_gemm_exhaustive_grid(
        _eval,
        space,
        memory_probe_fn=_mock_mem,
        heavy_processes_fn=lambda: [],
    )
    cmp = compare_gemm_autotuner_vs_grid(at, gr)

    assert at["unique_configs_evaluated"] < len(space)
    assert cmp["exact_optimum_match"] is True
    assert cmp["pct_of_grid_optimum"] == pytest.approx(100.0)
    assert cmp["grid_rank_of_autotuner"] == 1
    assert cmp["gain_over_default_pct"] > 40.0
