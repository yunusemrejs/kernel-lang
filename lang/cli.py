"""Command-line interface for kernel-lang (`compile` and `run k.x --ref ref.py`)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np

from harness.bench import run_abba_benchmark
from harness.contract import load_and_validate_contract
from harness.memory import DEFAULT_SWAP_GROWTH_THRESHOLD_MB, probe_memory
from harness.report import render_markdown, write_report
from harness.stats import fmt_trunc
from harness.thermal import THERMAL_DISCLOSURE
from kernels.baselines import check_allclose, ensure_metal_device, make_inputs, resolve_dtype
from lang import CompileResult, compile_file
from lang.autotuner import (
    KernelConfigEvaluator,
    TuneSpace,
    autotune_kernel,
    compare_autotuner_vs_grid,
    evaluate_exhaustive_grid,
)
from lang.codegen_msl import ALIAS_TO_IR_DTYPE

M1_PRO_DRAM_PEAK_GB_S = 200.0
CONTRACT_DTYPE_BYTES = {"fp32": 4, "f32": 4, "fp16": 2, "f16": 2, "bf16": 2}


def _load_ref_module(ref_path: Path) -> Any:
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference Python file not found: {ref_path}")
    spec = importlib.util.spec_from_file_location("kl_ref_module", str(ref_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load Python module from {ref_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_ref_callable(ref_mod: Any, kernel_name: str) -> Callable[..., Any]:
    for attr in ("perf_reference", "reference", "REF_FN", kernel_name):
        fn = getattr(ref_mod, attr, None)
        if callable(fn):
            return fn
    raise AttributeError(
        f"Reference module must define a callable `reference(...)`, `REF_FN`, or `{kernel_name}(...)`"
    )


def _get_correctness_ref_callable(ref_mod: Any, kernel_name: str) -> Callable[..., Any]:
    fn = getattr(ref_mod, "correctness_reference", None)
    if callable(fn):
        return fn
    return _get_ref_callable(ref_mod, kernel_name)


def _parse_shape_arg(text: str) -> tuple[int, ...]:
    parts = [p.strip() for p in text.replace("x", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError(f"Invalid shape specification: {text!r}")
    dims = tuple(int(p) for p in parts)
    if any(d <= 0 for d in dims):
        raise ValueError(f"Shape dimensions must be positive ints, got {dims}")
    return dims


def _default_contract_shapes(contract: dict[str, Any], rank: int) -> list[tuple[int, ...]]:
    test_shapes = contract["correctness"]["test_shapes"]
    if rank == 1:
        return [tuple(int(d) for d in s) for s in test_shapes["1d"]]
    if rank == 2:
        # Include contract 2D shapes plus sub-threadgroup odd shapes (1, 7, 15, 31, 33)
        extra_odd = [(1, 1), (1, 7), (3, 15), (5, 33)]
        base = [tuple(int(d) for d in s) for s in test_shapes["2d"]]
        seen = set()
        merged: list[tuple[int, ...]] = []
        for s in extra_odd + base:
            if s not in seen:
                seen.add(s)
                merged.append(s)
        return merged
    if rank == 3:
        return [tuple(int(d) for d in s) for s in test_shapes["3d"]]
    return [(2, 3, 5, 7)]


def _make_kernel_inputs(
    artifact: Any,
    shape: tuple[int, ...],
    dtype: str,
    ref_mod: Any,
    seed: int = 0,
) -> tuple[tuple[mx.array, ...], dict[str, Any]]:
    custom_maker = getattr(ref_mod, "make_inputs", None)
    scalars = dict(getattr(ref_mod, "SCALARS", {}) or {})
    if callable(custom_maker):
        arrs = custom_maker(shape, dtype=dtype, seed=seed)
        if not isinstance(arrs, tuple):
            arrs = (arrs,)
        return arrs, scalars

    in_bufs = [b for b in artifact.ir.buffers if b["access"] in ("read", "read_write")]
    shapes = [shape for _ in in_bufs]
    arrs = make_inputs(*shapes, dtype=dtype, seed=seed)
    return arrs, scalars


def _to_tuple(val: Any) -> tuple[mx.array, ...]:
    if isinstance(val, (tuple, list)):
        return tuple(val)
    return (val,)


def _estimate_m_min_bytes(
    artifact: Any,
    shape: tuple[int, ...],
    dtype: str,
    ref_mod: Any,
) -> int:
    fn = getattr(ref_mod, "m_min_bytes", None)
    bpe = CONTRACT_DTYPE_BYTES.get(dtype, 4)
    if callable(fn):
        return int(fn(shape, bpe))
    numel = 1
    for d in shape:
        numel *= d
    in_bufs = [b for b in artifact.ir.buffers if b["access"] in ("read", "read_write")]
    if artifact.kind == "reduction":
        outer = numel // shape[-1] if shape else 1
        return int((len(in_bufs) * numel + outer) * bpe)
    out_bufs = [b for b in artifact.ir.buffers if b["access"] == "write"]
    return int((len(in_bufs) + len(out_bufs)) * numel * bpe)


def run_kernel_pipeline(
    kernel_path: Path,
    ref_path: Path,
    *,
    dtypes: Sequence[str] | None = None,
    test_shapes: Sequence[tuple[int, ...]] | None = None,
    bench_shape: tuple[int, ...] | None = None,
    skip_bench: bool = False,
    warmup_iters: int = 10,
    trials: int = 25,
    inner_iters: int = 20,
    max_thermal: str = "nominal",
    swap_threshold_mb: float = DEFAULT_SWAP_GROWTH_THRESHOLD_MB,
    json_out: Path | None = None,
    md_out: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Compile kernel, verify correctness across shapes/dtypes, and benchmark via ABBA harness."""
    contract = load_and_validate_contract()
    compiled: CompileResult = compile_file(kernel_path)
    if not compiled.ok or compiled.artifact is None or compiled.ir is None:
        return 1, {
            "stage": "compile",
            "ok": False,
            "compile_diagnostics": compiled.diagnostics_payload(),
        }

    artifact = compiled.artifact
    ref_mod = _load_ref_module(ref_path)
    perf_ref_fn = _get_ref_callable(ref_mod, artifact.name)
    corr_ref_fn = _get_correctness_ref_callable(ref_mod, artifact.name)
    perf_baseline_label = str(getattr(ref_mod, "PERF_BASELINE_LABEL", "mlx_native"))
    corr_ref_label = str(getattr(ref_mod, "CORRECTNESS_REFERENCE_LABEL", perf_baseline_label))
    ensure_metal_device()

    in_bufs = [b for b in artifact.ir.buffers if b["access"] in ("read", "read_write")]
    primary_rank = in_bufs[0]["rank"] if in_bufs else 1

    if dtypes is None or len(dtypes) == 0:
        ref_dtypes = getattr(ref_mod, "DTYPES", None)
        resolved_dtypes = list(ref_dtypes) if ref_dtypes else ["fp32", "fp16", "bf16"]
    else:
        resolved_dtypes = list(dtypes)

    if test_shapes is None or len(test_shapes) == 0:
        ref_shapes = getattr(ref_mod, "TEST_SHAPES", None)
        resolved_shapes = (
            [tuple(int(d) for d in s) for s in ref_shapes]
            if ref_shapes
            else _default_contract_shapes(contract, primary_rank)
        )
    else:
        resolved_shapes = [tuple(int(d) for d in s) for s in test_shapes]

    is_reduction = bool(getattr(ref_mod, "IS_REDUCTION", artifact.kind == "reduction"))
    mlx_kernel = artifact.build_mlx_kernel()

    # 1. Correctness sweep
    correctness_checks: list[dict[str, Any]] = []
    all_correct = True
    for dt in resolved_dtypes:
        # Validate dtype alias
        resolve_dtype(dt)
        for idx, shape in enumerate(resolved_shapes):
            inputs, scalars = _make_kernel_inputs(artifact, shape, dt, ref_mod, seed=idx)
            launch = artifact.resolve_launch(inputs, scalars=scalars)
            actual_outs = tuple(mlx_kernel(**launch))
            mx.eval(*actual_outs)

            if scalars:
                expected_raw = corr_ref_fn(*inputs, **scalars)
            else:
                expected_raw = corr_ref_fn(*inputs)
            expected_outs = _to_tuple(expected_raw)
            mx.eval(*expected_outs)

            reduction_k = shape[-1] if is_reduction else None
            for out_idx, (act, exp) in enumerate(zip(actual_outs, expected_outs)):
                exp_np = np.asarray(exp.astype(mx.float32), dtype=np.float32)
                res = check_allclose(act, exp_np, dt, contract, reduction_k=reduction_k)
                if not res.passed:
                    all_correct = False
                correctness_checks.append(
                    {
                        "dtype": dt,
                        "shape": list(shape),
                        "output_index": out_idx,
                        "passed": res.passed,
                        "rtol": res.rtol,
                        "atol": res.atol,
                        "scaled_atol_applied": res.scaled_atol_applied,
                        "max_abs_err": res.max_abs_err,
                        "max_rel_err": res.max_rel_err,
                        "num_mismatches": res.num_mismatches,
                        "total_elements": res.total_elements,
                        "reason": res.reason,
                    }
                )

    payload: dict[str, Any] = {
        "contract_version": "0.2",
        "kernel_file": str(kernel_path),
        "ref_file": str(ref_path),
        "kernel_name": artifact.name,
        "kernel_kind": artifact.kind,
        "target_abi": "mlx_metal_kernel",
        "thermal_gating_disclosure": THERMAL_DISCLOSURE,
        "compile_diagnostics": compiled.diagnostics_payload(),
        "codegen_abi": artifact.to_abi_dict(),
        "correctness": {
            "passed": all_correct,
            "reference": corr_ref_label,
            "total_checks": len(correctness_checks),
            "passed_checks": sum(1 for c in correctness_checks if c["passed"]),
            "failed_checks": sum(1 for c in correctness_checks if not c["passed"]),
            "checks": correctness_checks,
        },
        "perf_baseline": perf_baseline_label,
        "benchmarks": [],
    }

    if not all_correct:
        if json_out is not None:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return 2, payload

    # 2. Benchmarking via ABBA harness
    if not skip_bench:
        if bench_shape is not None:
            b_shapes = [bench_shape]
        else:
            ref_b_shapes = getattr(ref_mod, "BENCH_SHAPES", None)
            if ref_b_shapes:
                b_shapes = [tuple(int(d) for d in ref_b_shapes[0])]
            else:
                b_shapes = [resolved_shapes[-1]]

        for dt in resolved_dtypes:
            for bshape in b_shapes:
                inputs, scalars = _make_kernel_inputs(artifact, bshape, dt, ref_mod, seed=100)
                launch = artifact.resolve_launch(inputs, scalars=scalars)

                pending_a: list[mx.array] = []
                pending_b: list[mx.array] = []

                def _run_ref() -> Any:
                    out = perf_ref_fn(*inputs, **scalars) if scalars else perf_ref_fn(*inputs)
                    pending_a.extend(_to_tuple(out))
                    return out

                def _run_kl() -> Any:
                    outs = mlx_kernel(**launch)
                    pending_b.extend(outs)
                    return outs

                def _sync() -> None:
                    if pending_a:
                        mx.eval(*pending_a)
                        pending_a.clear()
                    if pending_b:
                        mx.eval(*pending_b)
                        pending_b.clear()

                pre_mem = probe_memory()
                bench_result = run_abba_benchmark(
                    _run_ref,
                    _run_kl,
                    arm_a_meta={
                        "name": f"mlx_ref_{artifact.name}",
                        "backend": "mlx_native",
                        "kernel_id": artifact.name,
                        "shape": list(bshape),
                        "dtype": dt,
                    },
                    arm_b_meta={
                        "name": f"kernel_lang_{artifact.name}",
                        "backend": "mlx_metal_kernel",
                        "kernel_id": artifact.name,
                        "shape": list(bshape),
                        "dtype": dt,
                    },
                    sync_fn=_sync,
                    warmup_iters=warmup_iters,
                    trials=trials,
                    inner_iters=inner_iters,
                    max_allowed_thermal_state=max_thermal,
                    swap_growth_threshold_mb=swap_threshold_mb,
                    correctness_passed=True,
                    pass_notes=(
                        f"kernel-lang M1 ABBA benchmark for {artifact.name} shape={list(bshape)} dtype={dt}. "
                        f"Perf Arm A: {perf_baseline_label}. Correctness ref: {corr_ref_label}. "
                        f"{THERMAL_DISCLOSURE}"
                    ),
                )
                post_mem = probe_memory()

                m_min = _estimate_m_min_bytes(artifact, bshape, dt, ref_mod)
                a_med_ms = float(bench_result["stats"]["arm_a"]["median"])
                b_med_ms = float(bench_result["stats"]["arm_b"]["median"])
                a_gb_s = (m_min / (a_med_ms * 1e-3)) / 1e9 if a_med_ms > 0 else 0.0
                b_gb_s = (m_min / (b_med_ms * 1e-3)) / 1e9 if b_med_ms > 0 else 0.0
                a_bfu_pct = (a_gb_s / M1_PRO_DRAM_PEAK_GB_S) * 100.0
                b_bfu_pct = (b_gb_s / M1_PRO_DRAM_PEAK_GB_S) * 100.0

                run_swap_delta = float(bench_result["memory_report"]["swap_delta_mb"])
                outer_swap_delta = post_mem.swap_used_mb - pre_mem.swap_used_mb
                discarded_swap_n = len(bench_result["memory_report"]["discarded_swap_runs"])
                swap_flagged = (
                    run_swap_delta > swap_threshold_mb
                    or outer_swap_delta > swap_threshold_mb
                    or discarded_swap_n > 0
                )

                payload["benchmarks"].append(
                    {
                        "dtype": dt,
                        "shape": list(bshape),
                        "m_min_bytes": m_min,
                        "roofline": {
                            "dram_peak_gb_s": M1_PRO_DRAM_PEAK_GB_S,
                            "mlx_ref_gb_s": a_gb_s,
                            "mlx_ref_bfu_pct": a_bfu_pct,
                            "kernel_lang_gb_s": b_gb_s,
                            "kernel_lang_bfu_pct": b_bfu_pct,
                        },
                        "swap_growth_flagged": swap_flagged,
                        "swap_growth_threshold_mb": swap_threshold_mb,
                        "bench_result": bench_result,
                    }
                )

                # If json_out/md_out specified and single benchmark, write contract-valid report too
                if json_out is not None and md_out is not None and len(resolved_dtypes) == 1 and len(b_shapes) == 1:
                    write_report(bench_result, json_out, md_out)

    if json_out is not None and (skip_bench or len(payload["benchmarks"]) != 1 or md_out is None):
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if md_out is not None and (skip_bench or len(payload["benchmarks"]) != 1):
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(_render_run_summary_md(payload), encoding="utf-8")

    return 0, payload


def _render_run_summary_md(payload: dict[str, Any]) -> str:
    corr = payload["correctness"]
    lines = [
        f"# kernel-lang Run Report: `{payload['kernel_name']}`",
        "",
        f"- **Kernel File:** `{payload['kernel_file']}`",
        f"- **Reference File:** `{payload['ref_file']}`",
        f"- **Target ABI:** `{payload['target_abi']}`",
        f"- **Correctness:** **{'PASS' if corr['passed'] else 'FAIL'}** ({corr['passed_checks']}/{corr['total_checks']} checks)",
        "",
        f"> {payload['thermal_gating_disclosure']}",
        "",
    ]
    if payload["benchmarks"]:
        lines.extend(
            [
                "## Benchmark Results (ABBA, Student-t 95% CI, Truncated 4 Decimals)",
                "",
                "| Dtype | Shape | MLX Ref Med (ms) | kernel-lang Med (ms) | Paired Diff (%) | 95% CI (%) | KL BFU (%) | Swap Delta (MB) | Swap Flagged |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for b in payload["benchmarks"]:
            br = b["bench_result"]
            st = br["stats"]
            pd = st["paired_diff"]
            mem = br["memory_report"]
            lines.append(
                f"| `{b['dtype']}` | `{b['shape']}` | `{fmt_trunc(st['arm_a']['median'], 4)}` | "
                f"`{fmt_trunc(st['arm_b']['median'], 4)}` | `{fmt_trunc(pd['pct_diff'], 4)}%` | "
                f"`[{fmt_trunc(pd['ci_95_pct_low'], 4)}%, {fmt_trunc(pd['ci_95_pct_high'], 4)}%]` | "
                f"`{fmt_trunc(b['roofline']['kernel_lang_bfu_pct'], 2)}%` | "
                f"`{fmt_trunc(mem['swap_delta_mb'], 2)}` | `{b['swap_growth_flagged']}` |"
            )
    lines.append("")
    return "\n".join(lines)


def _print_run_console(payload: dict[str, Any]) -> None:
    if payload.get("stage") == "compile":
        print(json.dumps(payload["compile_diagnostics"], indent=2))
        return

    corr = payload["correctness"]
    status = "PASS" if corr["passed"] else "FAIL"
    print(f"kernel-lang run: {payload['kernel_name']} ({payload['kernel_kind']} -> {payload['target_abi']})")
    print(payload["thermal_gating_disclosure"])
    print(f"Correctness: {status} ({corr['passed_checks']}/{corr['total_checks']} shape/dtype checks)")
    for chk in corr["checks"]:
        tag = "OK  " if chk["passed"] else "FAIL"
        print(
            f"  [{tag}] dtype={chk['dtype']:<4} shape={str(chk['shape']):<14} "
            f"max_abs={chk['max_abs_err']:.3e} (atol={chk['atol']:.2e}, rtol={chk['rtol']:.1e})"
        )

    for b in payload["benchmarks"]:
        br = b["bench_result"]
        st = br["stats"]
        pd = st["paired_diff"]
        mem = br["memory_report"]
        th = br["thermal_report"]
        flag_str = "FLAGGED (>64MB swap growth)" if b["swap_growth_flagged"] else "OK"
        print(
            f"\nBenchmark [{b['dtype']} {b['shape']}] (ABBA {br['pass_criteria']['valid_trials']} valid trials, "
            f"thermal={th['max_observed_state']}, swap={flag_str}):"
        )
        print(
            f"  MLX ref med:     {fmt_trunc(st['arm_a']['median'], 4)} ms "
            f"({fmt_trunc(b['roofline']['mlx_ref_gb_s'], 2)} GB/s, {fmt_trunc(b['roofline']['mlx_ref_bfu_pct'], 2)}% BFU)"
        )
        print(
            f"  kernel-lang med: {fmt_trunc(st['arm_b']['median'], 4)} ms "
            f"({fmt_trunc(b['roofline']['kernel_lang_gb_s'], 2)} GB/s, {fmt_trunc(b['roofline']['kernel_lang_bfu_pct'], 2)}% BFU)"
        )
        print(
            f"  Paired diff:     {fmt_trunc(pd['pct_diff'], 4)}% "
            f"95% Student-t CI [{fmt_trunc(pd['ci_95_pct_low'], 4)}%, {fmt_trunc(pd['ci_95_pct_high'], 4)}%]"
        )
        print(
            f"  Memory pressure: {mem['memory_pressure_free_pct_before']}% ({mem['memory_pressure_level_before']}) -> "
            f"{mem['memory_pressure_free_pct_after']}% ({mem['memory_pressure_level_after']}); "
            f"swap {fmt_trunc(mem['swap_used_mb_before'], 2)} -> {fmt_trunc(mem['swap_used_mb_after'], 2)} MB "
            f"(delta {fmt_trunc(mem['swap_delta_mb'], 2)} MB, discarded_swap={len(mem['discarded_swap_runs'])})"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kernel-lang",
        description="kernel-lang compiler and runner targeting mlx_metal_kernel (Contract v0.2).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_compile = sub.add_parser("compile", help="Compile a .x kernel and emit JSON diagnostics / MSL.")
    p_compile.add_argument("kernel", type=Path, help="Path to .x kernel source file.")
    p_compile.add_argument("--dtype", default="f32", help="Default specialization dtype for generic <T>.")
    p_compile.add_argument("--emit-msl", action="store_true", help="Print generated body-only MSL.")
    p_compile.add_argument("--emit-ir", action="store_true", help="Print Contract v0.2 Kernel IR JSON.")
    p_compile.add_argument("--json", action="store_true", dest="as_json", help="Emit full JSON output.")

    p_run = sub.add_parser("run", help="Compile k.x, check correctness against --ref ref.py, and benchmark.")
    p_run.add_argument("kernel", type=Path, help="Path to .x kernel source file.")
    p_run.add_argument("--ref", type=Path, required=True, help="Path to Python/MLX reference module.")
    p_run.add_argument(
        "--dtype",
        action="append",
        dest="dtypes",
        help="Dtype(s) to test/bench (fp32, fp16, bf16). May be repeated.",
    )
    p_run.add_argument(
        "--shape",
        action="append",
        dest="shapes",
        help="Override correctness shape(s), e.g. --shape 33 or --shape 17,257. May be repeated.",
    )
    p_run.add_argument(
        "--bench-shape",
        type=str,
        default=None,
        help="Override benchmark shape, e.g. 4194304 or 1024,4096.",
    )
    p_run.add_argument("--skip-bench", action="store_true", help="Run compile + correctness only.")
    p_run.add_argument("--warmup-iters", type=int, default=10)
    p_run.add_argument("--trials", type=int, default=25)
    p_run.add_argument("--inner-iters", type=int, default=20)
    p_run.add_argument("--max-thermal", choices=["nominal", "fair"], default="nominal")
    p_run.add_argument("--swap-threshold-mb", type=float, default=DEFAULT_SWAP_GROWTH_THRESHOLD_MB)
    p_run.add_argument("--json-out", type=Path, default=None)
    p_run.add_argument("--md-out", type=Path, default=None)
    p_run.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output to stdout.")

    p_tune = sub.add_parser(
        "tune",
        help="Autotune a .x kernel and optionally verify against the exhaustive grid.",
    )
    p_tune.add_argument("kernel", type=Path, help="Path to .x kernel source file.")
    p_tune.add_argument("--ref", type=Path, required=True, help="Path to Python/MLX reference module.")
    p_tune.add_argument("--dtype", default="fp32", help="Dtype to tune (fp32, fp16, bf16).")
    p_tune.add_argument("--shape", default="2048,4096", help="Tensor shape to tune, e.g. 2048,4096.")
    p_tune.add_argument("--check-grid", action="store_true", help="Also run exhaustive grid check.")
    p_tune.add_argument("--json-out", type=Path, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "compile":
        ir_dt = ALIAS_TO_IR_DTYPE.get(args.dtype, args.dtype)
        res = compile_file(args.kernel, dtype_specialization={"T": ir_dt})
        if args.as_json or not res.ok:
            out: dict[str, Any] = res.diagnostics_payload()
            if res.ok and res.artifact is not None and res.ir is not None:
                if args.emit_ir:
                    out["ir"] = res.ir.to_contract_dict()
                if args.emit_msl:
                    out["codegen_abi"] = res.artifact.to_abi_dict()
            print(json.dumps(out, indent=2))
        else:
            assert res.artifact is not None and res.ir is not None
            if args.emit_ir:
                print(json.dumps(res.ir.to_contract_dict(), indent=2))
            elif args.emit_msl:
                print(res.artifact.source)
            else:
                print(res.diagnostics_json())
        return 0 if res.ok else 1

    if args.command == "run":
        shapes = [_parse_shape_arg(s) for s in args.shapes] if args.shapes else None
        bshape = _parse_shape_arg(args.bench_shape) if args.bench_shape else None
        code, payload = run_kernel_pipeline(
            args.kernel,
            args.ref,
            dtypes=args.dtypes,
            test_shapes=shapes,
            bench_shape=bshape,
            skip_bench=args.skip_bench,
            warmup_iters=args.warmup_iters,
            trials=args.trials,
            inner_iters=args.inner_iters,
            max_thermal=args.max_thermal,
            swap_threshold_mb=args.swap_threshold_mb,
            json_out=args.json_out,
            md_out=args.md_out,
        )
        if args.as_json:
            print(json.dumps(payload, indent=2))
        else:
            _print_run_console(payload)
        return code

    if args.command == "tune":
        compiled = compile_file(args.kernel)
        if not compiled.ok or compiled.artifact is None:
            print(compiled.diagnostics_json())
            return 1
        ref_mod = _load_ref_module(args.ref)
        corr_ref = _get_correctness_ref_callable(ref_mod, compiled.artifact.name)
        shape = _parse_shape_arg(args.shape)
        inputs, scalars = _make_kernel_inputs(compiled.artifact, shape, args.dtype, ref_mod, seed=100)
        exp_raw = corr_ref(*inputs, **scalars) if scalars else corr_ref(*inputs)
        exp_arr = _to_tuple(exp_raw)[0]
        mx.eval(exp_arr)
        exp_np = np.asarray(exp_arr.astype(mx.float32), dtype=np.float32)
        m_min = _estimate_m_min_bytes(compiled.artifact, shape, args.dtype, ref_mod)
        evaluator = KernelConfigEvaluator(
            compiled.artifact,
            inputs,
            exp_np,
            dtype=args.dtype,
            m_min_bytes=m_min,
            scalars=scalars,
            reduction_k=shape[-1],
        )
        space = TuneSpace()
        eval_cb = lambda cfg, w, tr, it: evaluator.evaluate(
            cfg, warmup_iters=w, trials=tr, inner_iters=it
        )
        batch_cb = lambda cfgs, w, tr, it: evaluator.evaluate_interleaved(
            cfgs, warmup_iters=w, trials=tr, inner_iters=it, shuffle_seed=42
        )
        tune_res = autotune_kernel(eval_cb, space, batch_eval_fn=batch_cb)
        out_payload: dict[str, Any] = {
            "kernel_file": str(args.kernel),
            "dtype": args.dtype,
            "shape": list(shape),
            "autotuner": tune_res,
        }
        if args.check_grid:
            grid_res = evaluate_exhaustive_grid(eval_cb, space, batch_eval_fn=batch_cb)
            out_payload["exhaustive_grid"] = grid_res
            out_payload["comparison"] = compare_autotuner_vs_grid(tune_res, grid_res)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out_payload["comparison"] if "comparison" in out_payload else tune_res["best_config"], indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
