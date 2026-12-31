"""Tests for kernel-lang parser, diagnostics, IR, MSL codegen, and CLI `run`."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from harness.contract import load_and_validate_contract, validate_benchmark_result
from harness.memory import MemorySnapshot, classify_memory_pressure
from harness.thermal import THERMAL_DISCLOSURE, THERMAL_ORDER, ThermalReading
from kernels.baselines import check_allclose, make_inputs
from lang import (
    COMPILE_DIAGNOSTICS_CONTRACT_VERSION,
    compile_file,
    compile_source,
    validate_compile_diagnostics,
    validate_kernel_ir,
)
from lang.cli import main as cli_main, run_kernel_pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONTRACT = load_and_validate_contract()


# ---------------------------------------------------------------------------
# 1. Parser & Lexer tests
# ---------------------------------------------------------------------------


def test_parse_and_lower_vec_add_and_row_sum() -> None:
    for rel in ("kernels/m1/vec_add.x", "kernels/m1/row_sum.x"):
        res = compile_file(REPO_ROOT / rel)
        assert res.ok, res.diagnostics_json()
        assert res.ir is not None
        assert res.artifact is not None
        validate_kernel_ir(res.ir.to_contract_dict())
        diag_payload = res.diagnostics_payload()
        validate_compile_diagnostics(diag_payload)
        assert diag_payload["ok"] is True
        assert diag_payload["diagnostics"] == []


def test_parse_comments_scalars_if_and_contextual_keywords() -> None:
    src = """
    // Line comment
    /* Multi-line
       block comment */
    kernel row_l2_norm<T: float>(
        x: in tensor<T>[M, N],
        eps: scalar<f32>,
        out: out tensor<T>[M],
    ) {
        parallel r in 0..M {
            let s = reduce_sum<f32>(c in 0..N) {
                let v = cast<f32>(x[r, c]);
                v * v
            };
            out[r] = cast<T>(sqrt(s + eps));
        }
    }
    """
    res = compile_source(src, filename="row_l2_norm.x")
    assert res.ok, res.diagnostics_json()
    assert res.ir is not None and res.ir.kind == "reduction"
    assert [s["name"] for s in res.ir.scalars] == ["eps"]


@pytest.mark.parametrize(
    ("src", "expected_code"),
    [
        ("", "KLE0005"),
        ("/* unterminated", "KLE0001"),
        ("kernel k(a: in tensor<f32>[N], out: out tensor<f32>[N]) { parallel i in 0..N { out[i] = a[i] + 1e; } }", "KLE0002"),
        ("kernel k(a: in tensor<f32>[N], out: out tensor<f32>[N]) { @ }", "KLE0003"),
        ("kernel k(a: in tensor<f32>[N], out: out tensor<f32>[N]) { parallel i in 0..N { out[i] = a[i] } }", "KLE0004"),
        ("kernel k(a: in tensor<f32>[N], out: out tensor<f32>[N]) { parallel i in 0..N { out[i] = a[i]; } } trailing", "KLE0006"),
    ],
)
def test_lexer_and_parser_diagnostics_with_spans_and_hints(src: str, expected_code: str) -> None:
    res = compile_source(src, filename="bad.x")
    assert not res.ok
    payload = res.diagnostics_payload()
    validate_compile_diagnostics(payload)
    assert payload["contract_version"] == COMPILE_DIAGNOSTICS_CONTRACT_VERSION
    assert payload["ok"] is False
    codes = [d["code"] for d in payload["diagnostics"]]
    assert expected_code in codes
    diag = next(d for d in payload["diagnostics"] if d["code"] == expected_code)
    assert diag["span"]["file"] == "bad.x"
    assert diag["span"]["line"] >= 1
    assert diag["span"]["col"] >= 1
    assert diag["span"]["end_line"] >= diag["span"]["line"]
    assert len(diag["fix_hints"]) >= 1


def test_parser_negative_boundary_excessive_nesting_does_not_crash() -> None:
    nested = "(" * 100 + "a[i]" + ")" * 100
    src = f"kernel k(a: in tensor<f32>[N], out: out tensor<f32>[N]) {{ parallel i in 0..N {{ out[i] = {nested}; }} }}"
    res = compile_source(src, filename="deep.x")
    assert not res.ok
    payload = res.diagnostics_payload()
    validate_compile_diagnostics(payload)
    assert any(d["code"] == "KLE0009" for d in payload["diagnostics"])


# ---------------------------------------------------------------------------
# 2. Semantic checker & Diagnostics tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "expected_code"),
    [
        # Duplicate param
        (
            "kernel k(a: in tensor<f32>[N], a: in tensor<f32>[N], out: out tensor<f32>[N]) { parallel i in 0..N { out[i] = a[i]; } }",
            "KLE0101",
        ),
        # Unknown type with typo suggestion
        (
            "kernel k(a: in tensor<f33>[N], out: out tensor<f32>[N]) { parallel i in 0..N { out[i] = a[i]; } }",
            "KLE0102",
        ),
        # Undefined identifier
        (
            "kernel k(a: in tensor<f32>[N], out: out tensor<f32>[N]) { parallel i in 0..N { out[i] = unknown_var; } }",
            "KLE0103",
        ),
        # Rank mismatch
        (
            "kernel k(a: in tensor<f32>[M, N], out: out tensor<f32>[M]) { parallel i in 0..M { out[i] = a[i]; } }",
            "KLE0104",
        ),
        # Write to read-only `in` buffer
        (
            "kernel k(a: in tensor<f32>[N], out: out tensor<f32>[N]) { parallel i in 0..N { a[i] = 1.0; out[i] = a[i]; } }",
            "KLE0105",
        ),
        # Read from write-only `out` buffer
        (
            "kernel k(a: in tensor<f32>[N], out: out tensor<f32>[N]) { parallel i in 0..N { out[i] = out[i]; } }",
            "KLE0105",
        ),
        # Type mismatch in assignment (f32 -> f16 without cast)
        (
            "kernel k(a: in tensor<f32>[N], out: out tensor<f16>[N]) { parallel i in 0..N { out[i] = a[i]; } }",
            "KLE0106",
        ),
        # Unknown builtin
        (
            "kernel k(a: in tensor<f32>[N], out: out tensor<f32>[N]) { parallel i in 0..N { out[i] = expp(a[i]); } }",
            "KLE0107",
        ),
        # Wrong builtin arity
        (
            "kernel k(a: in tensor<f32>[N], out: out tensor<f32>[N]) { parallel i in 0..N { out[i] = exp(a[i], a[i]); } }",
            "KLE0108",
        ),
        # Contract v0.2 forbids fp16 accumulator in reduce_sum
        (
            "kernel k(x: in tensor<f16>[M, N], out: out tensor<f16>[M]) { parallel r in 0..M { out[r] = reduce_sum<f16>(c in 0..N) { x[r, c] }; } }",
            "KLE0109",
        ),
        # Output never written
        (
            "kernel k(a: in tensor<f32>[N], out: out tensor<f32>[N]) { parallel i in 0..N { let v = a[i]; } }",
            "KLE0110",
        ),
        # Unbound symbolic dim on output
        (
            "kernel k(a: in tensor<f32>[N], out: out tensor<f32>[Q]) { parallel i in 0..N { out[i] = a[i]; } }",
            "KLE0111",
        ),
    ],
)
def test_semantic_error_diagnostics(src: str, expected_code: str) -> None:
    res = compile_source(src, filename="sem.x")
    assert not res.ok
    payload = res.diagnostics_payload()
    validate_compile_diagnostics(payload)
    codes = [d["code"] for d in payload["diagnostics"]]
    assert expected_code in codes
    diag = next(d for d in payload["diagnostics"] if d["code"] == expected_code)
    assert len(diag["fix_hints"]) >= 1


# ---------------------------------------------------------------------------
# 3. MSL Codegen & GPU Execution tests
# ---------------------------------------------------------------------------


def test_codegen_matches_frozen_mlx_metal_kernel_abi_fields() -> None:
    required_fields = set(CONTRACT["codegen_abi"]["targets"]["mlx_metal_kernel"]["required_fields"])
    for rel in ("kernels/m1/vec_add.x", "kernels/m1/row_sum.x"):
        res = compile_file(REPO_ROOT / rel)
        assert res.ok and res.artifact is not None
        abi = res.artifact.to_abi_dict()
        assert required_fields.issubset(abi.keys())
        # Body-only MSL must never emit full `kernel void` signature
        assert "kernel void" not in abi["source"]


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (3, 15), (7, 31), (5, 33), (17, 257)])
def test_codegen_fused_silu_mul_and_row_max_all_negative(dtype: str, shape: tuple[int, int]) -> None:
    silu_src = """
    kernel fused_silu_mul<T: float>(
        gate: in tensor<T>[M, D],
        up: in tensor<T>[M, D],
        out: out tensor<T>[M, D],
    ) {
        parallel (r, c) in (0..M, 0..D) {
            let g = cast<f32>(gate[r, c]);
            let u = cast<f32>(up[r, c]);
            out[r, c] = cast<T>(silu(g) * u);
        }
    }
    """
    res = compile_source(silu_src, filename="silu.x")
    assert res.ok and res.artifact is not None
    kern = res.artifact.build_mlx_kernel()
    gate, up = make_inputs(shape, shape, dtype=dtype, seed=42)
    out = kern(**res.artifact.resolve_launch([gate, up]))[0]
    exp = (gate.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32)) * up.astype(mx.float32)).astype(gate.dtype)
    mx.eval(out, exp)
    chk = check_allclose(out, np.asarray(exp.astype(mx.float32)), dtype, CONTRACT)
    assert chk, chk.reason

    # Row max with strictly negative inputs to verify -INFINITY init
    rmax_src = """
    kernel row_max<T: float>(
        x: in tensor<T>[M, N],
        out: out tensor<T>[M],
    ) {
        parallel r in 0..M {
            let m = reduce_max<f32>(c in 0..N) { cast<f32>(x[r, c]) };
            out[r] = cast<T>(m);
        }
    }
    """
    res_max = compile_source(rmax_src, filename="row_max.x")
    assert res_max.ok and res_max.artifact is not None
    kern_max = res_max.artifact.build_mlx_kernel()
    (x_raw,) = make_inputs(shape, dtype=dtype, seed=7)
    x_neg = -mx.abs(x_raw) - 5.0
    mx.eval(x_neg)
    out_max = kern_max(**res_max.artifact.resolve_launch([x_neg]))[0]
    exp_max = mx.max(x_neg, axis=-1)
    mx.eval(out_max, exp_max)
    chk_max = check_allclose(out_max, np.asarray(exp_max.astype(mx.float32)), dtype, CONTRACT)
    assert chk_max, chk_max.reason


def test_codegen_row_l2_norm_with_scalar_param() -> None:
    src = """
    kernel row_l2_norm<T: float>(
        x: in tensor<T>[M, N],
        eps: scalar<f32>,
        out: out tensor<T>[M],
    ) {
        parallel r in 0..M {
            let s = reduce_sum<f32>(c in 0..N) {
                let v = cast<f32>(x[r, c]);
                v * v
            };
            out[r] = cast<T>(sqrt(s + eps));
        }
    }
    """
    res = compile_source(src, filename="l2.x")
    assert res.ok and res.artifact is not None
    kern = res.artifact.build_mlx_kernel()
    (x,) = make_inputs((7, 33), dtype="fp32", seed=11)
    out = kern(**res.artifact.resolve_launch([x], scalars={"eps": 1e-6}))[0]
    exp = mx.sqrt(mx.sum(mx.square(x.astype(mx.float32)), axis=-1) + 1e-6)
    mx.eval(out, exp)
    chk = check_allclose(out, np.asarray(exp.astype(mx.float32)), "fp32", CONTRACT)
    assert chk, chk.reason


# ---------------------------------------------------------------------------
# 4. CLI `compile` and `run k.x --ref ref.py` tests
# ---------------------------------------------------------------------------


def test_cli_compile_success_and_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["compile", str(REPO_ROOT / "kernels/m1/vec_add.x"), "--json", "--emit-msl", "--emit-ir"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    validate_compile_diagnostics(out)
    validate_kernel_ir(out["ir"])
    assert "source" in out["codegen_abi"]

    bad_file = tmp_path / "broken.x"
    bad_file.write_text("kernel bad(a: in tensor<f32>[N]) { }", encoding="utf-8")
    rc_bad = cli_main(["compile", str(bad_file), "--json"])
    assert rc_bad == 1
    out_bad = json.loads(capsys.readouterr().out)
    validate_compile_diagnostics(out_bad)
    assert out_bad["ok"] is False
    assert len(out_bad["diagnostics"]) >= 1


def test_cli_run_correctness_odd_shapes_and_mismatch_failure(tmp_path: Path) -> None:
    rc, payload = run_kernel_pipeline(
        REPO_ROOT / "kernels/m1/vec_add.x",
        REPO_ROOT / "kernels/m1/vec_add_ref.py",
        dtypes=["fp32", "fp16", "bf16"],
        test_shapes=[(1,), (7,), (15,), (31,), (33,)],
        skip_bench=True,
    )
    assert rc == 0
    assert payload["correctness"]["passed"] is True
    assert payload["correctness"]["total_checks"] == 15
    assert "ProcessInfo.thermalState" in payload["thermal_gating_disclosure"]
    assert "powermetrics" in payload["thermal_gating_disclosure"]

    # Wrong reference must fail correctness with exit code 2
    wrong_ref = tmp_path / "wrong_ref.py"
    wrong_ref.write_text("import mlx.core as mx\ndef reference(a, b): return a - b\n", encoding="utf-8")
    rc_fail, fail_payload = run_kernel_pipeline(
        REPO_ROOT / "kernels/m1/vec_add.x",
        wrong_ref,
        dtypes=["fp32"],
        test_shapes=[(33,)],
        skip_bench=True,
    )
    assert rc_fail == 2
    assert fail_payload["correctness"]["passed"] is False


def test_cli_run_benchmark_records_memory_thermal_and_flags_swap_growth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Live small benchmark to verify end-to-end contract v0.2 benchmark_result & Student-t CI
    json_out = tmp_path / "bench.json"
    md_out = tmp_path / "bench.md"
    rc, payload = run_kernel_pipeline(
        REPO_ROOT / "kernels/m1/vec_add.x",
        REPO_ROOT / "kernels/m1/vec_add_ref.py",
        dtypes=["fp32"],
        test_shapes=[(1,), (31,), (33,)],
        bench_shape=(65536,),
        skip_bench=False,
        warmup_iters=2,
        trials=5,
        inner_iters=2,
        json_out=json_out,
        md_out=md_out,
    )
    assert rc == 0
    assert len(payload["benchmarks"]) == 1
    bench_entry = payload["benchmarks"][0]
    br = bench_entry["bench_result"]
    validate_benchmark_result(br)
    assert br["stats"]["paired_diff"]["ci_method"] == "student_t_95_mean"
    assert br["thermal_report"]["method"] == "ProcessInfo.thermalState"
    assert br["thermal_report"]["gpu_freq_gating"] == "unavailable_no_sudo"
    assert br["memory_report"]["swap_growth_threshold_mb"] == 64.0
    assert json_out.exists() and md_out.exists()

    # Now mock >64 MB swap growth during outer probe and confirm swap_growth_flagged=True
    snaps = iter(
        [
            MemorySnapshot(60.0, classify_memory_pressure(60.0), 8192.0, 1000.0, 7192.0, "2026-01-01T00:00:00Z", "mock"),
            MemorySnapshot(55.0, classify_memory_pressure(55.0), 8192.0, 1100.0, 7092.0, "2026-01-01T00:00:01Z", "mock"),
        ]
    )
    monkeypatch.setattr("lang.cli.probe_memory", lambda: next(snaps))
    rc2, payload2 = run_kernel_pipeline(
        REPO_ROOT / "kernels/m1/vec_add.x",
        REPO_ROOT / "kernels/m1/vec_add_ref.py",
        dtypes=["fp32"],
        test_shapes=[(33,)],
        bench_shape=(1024,),
        skip_bench=False,
        warmup_iters=1,
        trials=3,
        inner_iters=1,
    )
    assert rc2 == 0
    assert payload2["benchmarks"][0]["swap_growth_flagged"] is True
