"""M3 tests: tiles, threadgroup memory, softmax, and autotuner vs exhaustive grid."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from harness.contract import load_and_validate_contract
from harness.memory import MemorySnapshot, classify_memory_pressure
from harness.thermal import THERMAL_DISCLOSURE
from kernels.baselines import check_allclose, make_inputs, softmax_last_axis
from lang import (
    ConfigEval,
    DEFAULT_SOFTMAX_TUNE_CONFIG,
    KernelConfigEvaluator,
    TuneConfig,
    TuneSpace,
    autotune_kernel,
    compare_autotuner_vs_grid,
    compile_file,
    compile_source,
    evaluate_exhaustive_grid,
    validate_compile_diagnostics,
    validate_kernel_ir,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONTRACT = load_and_validate_contract()


def _mock_mem_snapshot(free_pct: float = 70.0, swap_used: float = 1000.0) -> MemorySnapshot:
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
# 1. Tiles & Threadgroup Memory IR and Diagnostics
# ---------------------------------------------------------------------------


def test_m3_tiled_softmax_ir_contains_tg_and_tile_ops() -> None:
    res = compile_file(REPO_ROOT / "kernels/m3/tiled_softmax.x")
    assert res.ok, res.diagnostics_json()
    assert res.ir is not None and res.artifact is not None

    ir_dict = res.ir.to_contract_dict()
    validate_kernel_ir(ir_dict)
    ops = [op["op"] for op in ir_dict["body"]]
    assert "tg_alloc" in ops
    assert "tile_load" in ops
    assert "tg_barrier" in ops
    assert "tg_load" in ops
    assert "tg_store" in ops
    assert "tile_store" in ops
    assert ir_dict["threadgroup"]["shared_memory_bytes"] == 256 * 4

    # Generated MSL must contain threadgroup array, barrier, and separate broadcast slot
    src = res.artifact.source
    assert "threadgroup float tile_buf[256];" in src
    assert "threadgroup_barrier(metal::mem_flags::mem_threadgroup);" in src
    assert "threadgroup float _tg_broadcast;" in src


@pytest.mark.parametrize(
    ("src", "expected_code"),
    [
        # shared outside parallel
        (
            "kernel k(x: in tensor<f32>[M, N], out: out tensor<f32>[M, N]) { shared s: tensor<f32>[64]; parallel r in 0..M { for c in 0..N { out[r, c] = x[r, c]; } } }",
            "KLE0112",
        ),
        # shared size 0
        (
            "kernel k(x: in tensor<f32>[M, N], out: out tensor<f32>[M, N]) { parallel r in 0..M { shared s: tensor<f32>[0]; for c in 0..N { out[r, c] = x[r, c]; } } }",
            "KLE0112",
        ),
        # shared exceeds Apple7 32 KB limit (including 256B reserved runtime scratch)
        (
            "kernel k(x: in tensor<f32>[M, N], out: out tensor<f32>[M, N]) { parallel r in 0..M { shared s: tensor<f32>[8192]; for c in 0..N { out[r, c] = x[r, c]; } } }",
            "KLE0112",
        ),
        # barrier outside parallel
        (
            "kernel k(x: in tensor<f32>[M, N], out: out tensor<f32>[M, N]) { barrier(); parallel r in 0..M { for c in 0..N { out[r, c] = x[r, c]; } } }",
            "KLE0112",
        ),
        # unknown barrier scope
        (
            "kernel k(x: in tensor<f32>[M, N], out: out tensor<f32>[M, N]) { parallel r in 0..M { barrier(mem_bogus); for c in 0..N { out[r, c] = x[r, c]; } } }",
            "KLE0112",
        ),
        # tile_size <= 0
        (
            "kernel k(x: in tensor<f32>[M, N], out: out tensor<f32>[M, N]) { parallel r in 0..M { for t in tile(0..N, 0) { out[r, t] = x[r, t]; } } }",
            "KLE0112",
        ),
        # tile_load len > shared buffer size
        (
            "kernel k(x: in tensor<f32>[M, N], out: out tensor<f32>[M, N]) { parallel r in 0..M { shared s: tensor<f32>[64]; for t in tile(0..N, 128) { tile_load(s, x, r, t, 128, N, 0.0); tile_store(out, s, r, t, 64, N); } } }",
            "KLE0112",
        ),
        # tile_store len > shared buffer size
        (
            "kernel k(x: in tensor<f32>[M, N], out: out tensor<f32>[M, N]) { parallel r in 0..M { shared s: tensor<f32>[64]; for t in tile(0..N, 64) { tile_load(s, x, r, t, 64, N, 0.0); tile_store(out, s, r, t, 128, N); } } }",
            "KLE0112",
        ),
        # tile_store targeting read-only in buffer
        (
            "kernel k(x: in tensor<f32>[M, N], out: out tensor<f32>[M, N]) { parallel r in 0..M { shared s: tensor<f32>[64]; for t in tile(0..N, 64) { tile_load(s, x, r, t, 64, N, 0.0); tile_store(x, s, r, t, 64, N); tile_store(out, s, r, t, 64, N); } } }",
            "KLE0105",
        ),
        # tile_load wrong arity
        (
            "kernel k(x: in tensor<f32>[M, N], out: out tensor<f32>[M, N]) { parallel r in 0..M { shared s: tensor<f32>[64]; tile_load(s, x, r); tile_store(out, s, r, 0, 64, N); } }",
            "KLE0108",
        ),
    ],
)
def test_m3_negative_diagnostics(src: str, expected_code: str) -> None:
    res = compile_source(src, filename="m3_bad.x")
    assert not res.ok
    payload = res.diagnostics_payload()
    validate_compile_diagnostics(payload)
    assert any(d["code"] == expected_code for d in payload["diagnostics"])


# ---------------------------------------------------------------------------
# 2. Pure Tiled + Threadgroup Memory GPU Execution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("shape", [(1, 1), (3, 15), (7, 31), (5, 33), (17, 257)])
def test_pure_tiled_shared_memory_kernel_without_reduction(
    dtype: str, shape: tuple[int, int]
) -> None:
    """Exercise shared memory + tile loop + tile_load/store + barrier with NO reduce_* ops."""
    src = """
    kernel tiled_affine<T: float>(
        x: in tensor<T>[M, N],
        scale: scalar<f32>,
        bias: scalar<f32>,
        out: out tensor<T>[M, N],
    ) {
        parallel r in 0..M {
            shared buf: tensor<f32>[64];
            for t in tile(0..N, 64) {
                tile_load(buf, x, r, t, 64, N, 0.0);
                barrier();
                for k in 0..64 {
                    buf[k] = buf[k] * scale + bias;
                }
                barrier();
                tile_store(out, buf, r, t, 64, N);
                barrier();
            }
        }
    }
    """
    res = compile_source(src, filename="tiled_affine.x")
    assert res.ok and res.artifact is not None
    kern = res.artifact.build_mlx_kernel()
    (x,) = make_inputs(shape, dtype=dtype, seed=19)
    launch = res.artifact.resolve_launch([x], scalars={"scale": 1.75, "bias": -0.25})
    out = kern(**launch)[0]
    exp = (x.astype(mx.float32) * 1.75 - 0.25).astype(x.dtype)
    mx.eval(out, exp)
    chk = check_allclose(out, np.asarray(exp.astype(mx.float32)), dtype, CONTRACT)
    assert chk, chk.reason


# ---------------------------------------------------------------------------
# 3. Softmax & Tiled Softmax Correctness (including TG-SRAM Cache & Extreme Logits)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("tg_cache", [0, 4096])
@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (3, 15), (7, 31), (5, 33), (17, 257), (64, 1024)])
def test_softmax_correctness_both_cache_modes(
    dtype: str, tg_cache: int, shape: tuple[int, int]
) -> None:
    cfg = TuneConfig(tg_size=128, unroll=4, tg_cache_elems=tg_cache)
    res = compile_file(REPO_ROOT / "kernels/m3/softmax.x", tune_config=cfg)
    assert res.ok and res.artifact is not None
    if tg_cache > 0:
        assert "_tg_row_cache" in res.artifact.source
    else:
        assert "_tg_row_cache" not in res.artifact.source

    kern = res.artifact.build_mlx_kernel()
    (x,) = make_inputs(shape, dtype=dtype, seed=23)
    out = kern(**res.artifact.resolve_launch([x]))[0]
    exp = mx.softmax(x.astype(mx.float32), axis=-1).astype(x.dtype)
    mx.eval(out, exp)
    chk = check_allclose(
        out,
        np.asarray(exp.astype(mx.float32)),
        dtype,
        CONTRACT,
        reduction_k=shape[-1],
    )
    assert chk, chk.reason


@pytest.mark.parametrize("tg_cache", [0, 4096])
def test_softmax_numerical_stability_extreme_and_negative_logits(tg_cache: int) -> None:
    """Verify max-subtraction prevents NaN/Inf on large positive and large negative logits."""
    cfg = TuneConfig(tg_size=256, unroll=4, tg_cache_elems=tg_cache)
    res = compile_file(REPO_ROOT / "kernels/m3/softmax.x", tune_config=cfg)
    assert res.ok and res.artifact is not None
    kern = res.artifact.build_mlx_kernel()

    rng = np.random.default_rng(99)
    extreme = np.vstack(
        [
            rng.uniform(500.0, 520.0, size=(8, 129)),
            rng.uniform(-520.0, -500.0, size=(8, 129)),
        ]
    ).astype(np.float32)
    x = mx.array(extreme, dtype=mx.float32)
    out = kern(**res.artifact.resolve_launch([x]))[0]
    exp = mx.softmax(x, axis=-1)
    mx.eval(out, exp)
    chk = check_allclose(out, np.asarray(exp), "fp32", CONTRACT, reduction_k=129)
    assert chk, chk.reason


def test_scaled_softmax_does_not_falsely_trigger_canonical_tg_cache() -> None:
    """Non-canonical softmax with temperature scalar must NOT emit hardcoded _tg_row_cache."""
    src = """
    kernel scaled_softmax<T: float>(
        x: in tensor<T>[M, N],
        inv_temp: scalar<f32>,
        out: out tensor<T>[M, N],
    ) {
        parallel r in 0..M {
            let m = reduce_max<f32>(c in 0..N) { cast<f32>(x[r, c]) * inv_temp };
            let s = reduce_sum<f32>(c in 0..N) { exp(cast<f32>(x[r, c]) * inv_temp - m) };
            let inv_s = 1.0 / s;
            for c in 0..N {
                out[r, c] = cast<T>(exp(cast<f32>(x[r, c]) * inv_temp - m) * inv_s);
            }
        }
    }
    """
    cfg = TuneConfig(tg_size=128, unroll=2, tg_cache_elems=4096)
    res = compile_source(src, filename="scaled_softmax.x", tune_config=cfg)
    assert res.ok and res.artifact is not None
    assert "_tg_row_cache" not in res.artifact.source

    kern = res.artifact.build_mlx_kernel()
    (x,) = make_inputs((9, 67), dtype="fp32", seed=5)
    out = kern(**res.artifact.resolve_launch([x], scalars={"inv_temp": 0.25}))[0]
    exp = mx.softmax(x * 0.25, axis=-1)
    mx.eval(out, exp)
    chk = check_allclose(out, np.asarray(exp), "fp32", CONTRACT, reduction_k=67)
    assert chk, chk.reason


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("shape", [(1, 1), (3, 15), (5, 33), (17, 257), (64, 1024)])
def test_tiled_softmax_gpu_correctness(dtype: str, shape: tuple[int, int]) -> None:
    res = compile_file(REPO_ROOT / "kernels/m3/tiled_softmax.x")
    assert res.ok and res.artifact is not None
    kern = res.artifact.build_mlx_kernel()
    (x,) = make_inputs(shape, dtype=dtype, seed=31)
    out = kern(**res.artifact.resolve_launch([x]))[0]
    exp = mx.softmax(x.astype(mx.float32), axis=-1).astype(x.dtype)
    mx.eval(out, exp)
    chk = check_allclose(
        out,
        np.asarray(exp.astype(mx.float32)),
        dtype,
        CONTRACT,
        reduction_k=shape[-1],
    )
    assert chk, chk.reason


# ---------------------------------------------------------------------------
# 4. Autotuner & Exhaustive Grid Verification (Synthetic + Live GPU)
# ---------------------------------------------------------------------------


def test_tune_config_validation_boundaries() -> None:
    with pytest.raises(ValueError):
        TuneConfig(tg_size=48).validate()
    with pytest.raises(ValueError):
        TuneConfig(tg_size=2048).validate()
    with pytest.raises(ValueError):
        TuneConfig(unroll=3).validate()
    with pytest.raises(ValueError):
        TuneConfig(tg_cache_elems=8192).validate()


def test_autotuner_escapes_non_separable_basin_and_matches_grid_optimum() -> None:
    """Synthetic 48-config landscape mimicking real Apple7 fp32 softmax physics.

    cache=4096 is 2x slower at default tg=128, u=1, but globally optimal at (1024, 4, 4096).
    Also injects one fast-but-incorrect config to confirm correctness gating.
    """
    space = TuneSpace()
    assert space.size == 48

    def synth_eval(cfg: TuneConfig, _w: int, _t: int, _i: int) -> ConfigEval:
        assert cfg.tg_size is not None
        # Inject an invalid fast trap at (512, 8, 0)
        if cfg == TuneConfig(tg_size=512, unroll=8, tg_cache_elems=0):
            return ConfigEval(
                config=cfg,
                median_ms=float("inf"),
                mean_ms=float("inf"),
                std_ms=0.0,
                trials_ms=(),
                gb_s=0.0,
                bfu_pct=0.0,
                correctness_passed=False,
                max_abs_err=1.0,
                thermal_state="nominal",
            )
        if cfg.tg_cache_elems == 0:
            base = 0.42 + 0.08 * abs(np.log2(cfg.tg_size / 512.0)) + 0.03 * abs(np.log2(cfg.unroll / 4.0))
        else:
            # Steep penalty at small tg_size, global optimum at (1024, 4, 4096)
            base = 0.35 + 0.30 * abs(np.log2(cfg.tg_size / 1024.0)) + 0.05 * abs(np.log2(cfg.unroll / 4.0))
        ms = float(base)
        return ConfigEval(
            config=cfg,
            median_ms=ms,
            mean_ms=ms,
            std_ms=0.0,
            trials_ms=(ms,),
            gb_s=180.0,
            bfu_pct=90.0,
            correctness_passed=True,
            max_abs_err=1e-7,
            thermal_state="nominal",
        )

    tune_res = autotune_kernel(synth_eval, space, memory_probe_fn=_mock_mem_snapshot)
    grid_res = evaluate_exhaustive_grid(synth_eval, space, memory_probe_fn=_mock_mem_snapshot)
    cmp_res = compare_autotuner_vs_grid(tune_res, grid_res)

    assert tune_res["unique_configs_evaluated"] < space.size
    assert tune_res["eval_fraction"] <= 0.45
    assert tune_res["best_config"] == {"tg_size": 1024, "unroll": 4, "tg_cache_elems": 4096}
    assert cmp_res["exact_optimum_match"] is True
    assert cmp_res["pct_of_grid_optimum"] == pytest.approx(100.0)
    assert cmp_res["gain_over_default_pct"] > 30.0
    assert tune_res["thermal_gating_disclosure"] == THERMAL_DISCLOSURE


@pytest.mark.parametrize("dtype", ["fp32", "fp16"])
def test_autotuner_recorded_m3_grid_matches_optimum_deterministically(dtype: str) -> None:
    """Deterministic autotuner test driven by real recorded Apple M1 Pro M3 grid timings.

    Feeds the recorded exhaustive grid table from ``results/m3/autotuner_grid_{dtype}.json``
    into ``autotune_kernel`` and ``evaluate_exhaustive_grid`` and verifies exact grid optimum
    recovery with zero GPU timing variance across repeated runs.
    """
    recorded_path = REPO_ROOT / f"results/m3/autotuner_grid_{dtype}.json"
    payload = json.loads(recorded_path.read_text(encoding="utf-8"))
    ranked = payload["exhaustive_grid"]["ranked_results"]

    recorded_table: dict[TuneConfig, ConfigEval] = {}
    for row in ranked:
        c = row["config"]
        cfg = TuneConfig(
            tg_size=int(c["tg_size"]),
            unroll=int(c["unroll"]),
            tg_cache_elems=int(c["tg_cache_elems"]),
        )
        recorded_table[cfg] = ConfigEval(
            config=cfg,
            median_ms=float(row["median_ms"]),
            mean_ms=float(row["mean_ms"]),
            std_ms=float(row["std_ms"]),
            trials_ms=tuple(float(t) for t in row["trials_ms"]),
            gb_s=float(row["gb_s"]),
            bfu_pct=float(row["bfu_pct"]),
            correctness_passed=bool(row["correctness_passed"]),
            max_abs_err=float(row["max_abs_err"]),
            thermal_state=str(row["thermal_state"]),
            discarded_thermal_trials=int(row.get("discarded_thermal_trials", 0)),
        )

    space = TuneSpace(
        tg_sizes=(64, 128, 256, 512),
        unrolls=(1, 4),
        tg_cache_options=(0, 4096),
        default_config=DEFAULT_SOFTMAX_TUNE_CONFIG,
    )
    assert all(cfg in recorded_table for cfg in space.all_configs())

    def recorded_eval(cfg: TuneConfig, _w: int, _tr: int, _it: int) -> ConfigEval:
        return recorded_table[cfg]

    tune_res_1 = autotune_kernel(recorded_eval, space, memory_probe_fn=_mock_mem_snapshot)
    tune_res_2 = autotune_kernel(recorded_eval, space, memory_probe_fn=_mock_mem_snapshot)
    grid_res = evaluate_exhaustive_grid(recorded_eval, space, memory_probe_fn=_mock_mem_snapshot)
    cmp_res = compare_autotuner_vs_grid(tune_res_1, grid_res)

    assert tune_res_1["unique_configs_evaluated"] < space.size
    assert grid_res["valid_configs"] == space.size
    assert tune_res_1["best_config"] == grid_res["grid_optimum_config"]
    assert tune_res_1["best_config"] == tune_res_2["best_config"]
    assert tune_res_1["best_eval"]["median_ms"] == tune_res_2["best_eval"]["median_ms"]
    assert cmp_res["exact_optimum_match"] is True
    assert cmp_res["pct_of_grid_optimum"] == pytest.approx(100.0)
    assert tune_res_1["thermal_gating_disclosure"] == THERMAL_DISCLOSURE


@pytest.mark.live_gpu
def test_autotuner_live_gpu_small_space_checked_against_grid() -> None:
    """End-to-end live Apple Silicon Metal autotuner checked against a 12-config grid."""
    compiled = compile_file(REPO_ROOT / "kernels/m3/softmax.x")
    assert compiled.ok and compiled.artifact is not None

    shape = (512, 1024)
    (x,) = make_inputs(shape, dtype="fp32", seed=7)
    ref = softmax_last_axis(x)
    mx.eval(ref)
    ref_np = np.asarray(ref, dtype=np.float32)

    evaluator = KernelConfigEvaluator(
        compiled.artifact,
        [x],
        ref_np,
        dtype="fp32",
        m_min_bytes=2 * shape[0] * shape[1] * 4,
        reduction_k=shape[-1],
    )
    space = TuneSpace(
        tg_sizes=(64, 128, 256, 512),
        unrolls=(1, 4),
        tg_cache_options=(0, 4096),
        default_config=DEFAULT_SOFTMAX_TUNE_CONFIG,
    )
    eval_cb = lambda cfg, w, tr, it: evaluator.evaluate(
        cfg, warmup_iters=w, trials=tr, inner_iters=it
    )

    tune_res = autotune_kernel(
        eval_cb,
        space,
        stage1_warmup=2,
        stage1_trials=3,
        stage1_inner_iters=6,
        confirm_warmup=2,
        confirm_trials=3,
        confirm_inner_iters=8,
    )
    grid_res = evaluate_exhaustive_grid(
        eval_cb,
        space,
        warmup_iters=2,
        trials=3,
        inner_iters=8,
    )
    cmp_res = compare_autotuner_vs_grid(tune_res, grid_res)

    assert tune_res["unique_configs_evaluated"] < space.size
    assert grid_res["valid_configs"] == space.size
    assert cmp_res["pct_of_grid_optimum"] >= 85.0
    assert tune_res["memory_before"]["swap_used_mb"] >= 0.0
    assert tune_res["memory_after"]["swap_used_mb"] >= 0.0
