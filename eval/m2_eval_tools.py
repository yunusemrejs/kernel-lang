"""CLI compile & run tools for M2 & Post-M3 evaluation across both arms."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys
import traceback
from typing import Any, Callable

import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.m2_tasks import (
    M1_PRO_DRAM_PEAK_GB_S,
    POST_M3_SUBSET_IDS,
    bootstrap_paired_ci_95,
    capture_raw_mem_cmds,
    evaluate_task_perf_pass,
    load_prereg_tasks,
    make_task_inputs,
    task_correctness_ref,
    task_m_min_bytes,
    task_output_count,
    task_perf_baseline_label,
    task_perf_ref,
    task_reduction_k_for_tol,
)
from harness.bench import run_abba_benchmark
from harness.contract import load_and_validate_contract
from harness.memory import DEFAULT_SWAP_GROWTH_THRESHOLD_MB, probe_memory
from harness.thermal import THERMAL_DISCLOSURE
from kernels.baselines import check_allclose, ensure_metal_device, resolve_dtype
from lang import compile_file
from lang.codegen_msl import ALIAS_TO_IR_DTYPE


def _to_array_tuple(val: Any, expected_count: int) -> tuple[mx.array, ...]:
    if isinstance(val, (tuple, list)):
        arrs = tuple(val)
    else:
        arrs = (val,)
    if len(arrs) != expected_count:
        raise ValueError(f"Expected {expected_count} output tensor(s), got {len(arrs)}")
    for idx, a in enumerate(arrs):
        if not isinstance(a, mx.array):
            raise TypeError(f"Output[{idx}] expected mx.array, got {type(a).__name__}")
    return arrs


def _load_python_module(path: Path, mod_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_msl_uses_metal_kernel(source_text: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(source_text)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "metal_kernel":
            return True, ""
    return False, "Candidate Python module does not reference `mx.fast.metal_kernel`."


def compile_kernel_lang(candidate_path: Path, task_id: str) -> tuple[int, dict[str, Any]]:
    task = load_prereg_tasks()[task_id]
    dtypes = task["dtypes"]
    probe_shape = tuple(int(d) for d in task["shapes"]["test"][0])
    n_out = task_output_count(task_id)

    per_dtype: list[dict[str, Any]] = []
    all_ok = True
    first_artifact = None
    first_diag_payload = None

    for dt in dtypes:
        ir_dt = ALIAS_TO_IR_DTYPE.get(dt, dt)
        res = compile_file(candidate_path, dtype_specialization={"T": ir_dt})
        payload = res.diagnostics_payload()
        if first_diag_payload is None:
            first_diag_payload = payload
        per_dtype.append({"dtype": dt, "ok": res.ok, "diagnostics_payload": payload})
        if not res.ok:
            all_ok = False
        elif first_artifact is None and res.artifact is not None:
            first_artifact = res.artifact

    metal_jit_checks: list[dict[str, Any]] = []
    if all_ok and first_artifact is not None:
        ensure_metal_device()
        try:
            mlx_kernel = first_artifact.build_mlx_kernel()
            for dt in dtypes:
                inputs, scalars = make_task_inputs(task_id, probe_shape, dt, seed=0)
                launch = first_artifact.resolve_launch(inputs, scalars=scalars)
                outs = _to_array_tuple(mlx_kernel(**launch), n_out)
                mx.eval(*outs)
                metal_jit_checks.append({"dtype": dt, "ok": True, "error": None})
        except Exception as exc:
            all_ok = False
            metal_jit_checks.append(
                {
                    "dtype": "metal_jit",
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            )

    return (0 if all_ok else 1), {
        "arm": "kernel_lang",
        "task_id": task_id,
        "candidate_path": str(candidate_path),
        "ok": all_ok,
        "compile_diagnostics": first_diag_payload,
        "per_dtype_diagnostics": per_dtype,
        "metal_jit_checks": metal_jit_checks,
        "codegen_abi": first_artifact.to_abi_dict() if first_artifact is not None else None,
    }


def compile_raw_msl(candidate_path: Path, task_id: str) -> tuple[int, dict[str, Any]]:
    task = load_prereg_tasks()[task_id]
    dtypes = task["dtypes"]
    probe_shape = tuple(int(d) for d in task["shapes"]["test"][0])
    n_out = task_output_count(task_id)

    try:
        src = candidate_path.read_text(encoding="utf-8")
    except Exception as exc:
        return 1, {"arm": "mlx_metal_kernel_raw_msl", "task_id": task_id, "ok": False, "stage": "read", "error": f"{type(exc).__name__}: {exc}"}

    ast_ok, ast_err = _check_msl_uses_metal_kernel(src)
    if not ast_ok:
        return 1, {"arm": "mlx_metal_kernel_raw_msl", "task_id": task_id, "ok": False, "stage": "parse_or_contract", "error": ast_err}

    try:
        mod = _load_python_module(candidate_path, f"m2_msl_{task_id}")
    except Exception as exc:
        return 1, {
            "arm": "mlx_metal_kernel_raw_msl",
            "task_id": task_id,
            "ok": False,
            "stage": "import",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    build_fn = getattr(mod, "build_kernel", None)
    run_fn = getattr(mod, "run_kernel", None)
    if not callable(build_fn) or not callable(run_fn):
        return 1, {
            "arm": "mlx_metal_kernel_raw_msl",
            "task_id": task_id,
            "ok": False,
            "stage": "interface",
            "error": "Module must define callable `build_kernel()` and `run_kernel(kernel, *inputs, **scalars)`.",
        }

    ensure_metal_device()
    try:
        raw_kernel = build_fn()
    except Exception as exc:
        return 1, {
            "arm": "mlx_metal_kernel_raw_msl",
            "task_id": task_id,
            "ok": False,
            "stage": "build_kernel",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    if not callable(raw_kernel):
        return 1, {
            "arm": "mlx_metal_kernel_raw_msl",
            "task_id": task_id,
            "ok": False,
            "stage": "build_kernel",
            "error": f"build_kernel() must return a callable mx.fast.metal_kernel, got {type(raw_kernel).__name__}",
        }

    per_dtype: list[dict[str, Any]] = []
    all_ok = True
    for dt in dtypes:
        call_count = 0

        def _counting_kernel(*a: Any, **kw: Any) -> Any:
            nonlocal call_count
            call_count += 1
            return raw_kernel(*a, **kw)

        try:
            inputs, scalars = make_task_inputs(task_id, probe_shape, dt, seed=0)
            out = run_fn(_counting_kernel, *inputs, **scalars) if scalars else run_fn(_counting_kernel, *inputs)
            arrs = _to_array_tuple(out, n_out)
            mx.eval(*arrs)
            if call_count < 1:
                all_ok = False
                per_dtype.append({"dtype": dt, "ok": False, "error": "run_kernel did not invoke `kernel`."})
            else:
                per_dtype.append({"dtype": dt, "ok": True, "metal_kernel_calls": call_count, "error": None})
        except Exception as exc:
            all_ok = False
            per_dtype.append(
                {"dtype": dt, "ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            )

    return (0 if all_ok else 1), {
        "arm": "mlx_metal_kernel_raw_msl",
        "task_id": task_id,
        "candidate_path": str(candidate_path),
        "ok": all_ok,
        "stage": "metal_compile_probe",
        "probe_shape": list(probe_shape),
        "per_dtype_compile": per_dtype,
    }


def _run_correctness_and_bench(
    *,
    arm: str,
    task_id: str,
    candidate_path: Path,
    invoke_fn: Callable[[tuple[mx.array, ...], dict[str, Any]], tuple[mx.array, ...]],
    verify_kernel_invoked: Callable[[], int] | None = None,
    skip_bench: bool = False,
    warmup_iters: int = 5,
    trials: int = 25,
    inner_iters: int = 15,
    max_thermal: str = "nominal",
    swap_threshold_mb: float = DEFAULT_SWAP_GROWTH_THRESHOLD_MB,
) -> tuple[int, dict[str, Any]]:
    contract = load_and_validate_contract()
    task = load_prereg_tasks()[task_id]
    dtypes = list(task["dtypes"])
    test_shapes = [tuple(int(d) for d in s) for s in task["shapes"]["test"]]
    bench_shapes = [tuple(int(d) for d in s) for s in task["shapes"]["benchmark"]]
    n_out = task_output_count(task_id)
    ensure_metal_device()

    checks: list[dict[str, Any]] = []
    all_correct = True
    for dt in dtypes:
        resolve_dtype(dt)
        shape_cases: list[tuple[tuple[int, ...], bool, str]] = [(sh, False, "standard") for sh in test_shapes]
        if task_id == "T05":
            shape_cases.append(((17, 257), True, "all_negative"))

        for idx, (shape, all_neg, tag) in enumerate(shape_cases):
            inputs, scalars = make_task_inputs(task_id, shape, dt, seed=idx, all_negative=all_neg)
            before_calls = verify_kernel_invoked() if verify_kernel_invoked is not None else 0
            try:
                actual_outs = invoke_fn(inputs, scalars)
                mx.eval(*actual_outs)
                after_calls = verify_kernel_invoked() if verify_kernel_invoked is not None else 1
                if verify_kernel_invoked is not None and after_calls <= before_calls:
                    raise RuntimeError("Candidate did not invoke the Metal kernel during run_kernel().")
            except Exception as exc:
                all_correct = False
                checks.append(
                    {
                        "dtype": dt,
                        "shape": list(shape),
                        "case": tag,
                        "passed": False,
                        "runtime_error": f"{type(exc).__name__}: {exc}",
                        "reason": f"runtime_error: {type(exc).__name__}: {exc}",
                    }
                )
                continue

            expected_outs = _to_array_tuple(task_correctness_ref(task_id, inputs, scalars), n_out)
            mx.eval(*expected_outs)
            for out_idx, (act, exp) in enumerate(zip(actual_outs, expected_outs)):
                exp_np = np.asarray(exp.astype(mx.float32), dtype=np.float32)
                res = check_allclose(act, exp_np, dt, contract, reduction_k=task_reduction_k_for_tol(task_id, shape))
                if not res.passed:
                    all_correct = False
                entry: dict[str, Any] = {
                    "dtype": dt,
                    "shape": list(shape),
                    "case": tag if n_out == 1 else f"{tag}_out{out_idx}",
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
                checks.append(entry)

    correctness_report = {
        "passed": all_correct,
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "failed_checks": sum(1 for c in checks if not c["passed"]),
        "checks": checks,
    }
    if not all_correct:
        return 2, {
            "arm": arm,
            "task_id": task_id,
            "task_name": task["name"],
            "candidate_path": str(candidate_path),
            "thermal_gating_disclosure": THERMAL_DISCLOSURE,
            "correctness_report": correctness_report,
            "perf_passed": False,
            "perf_evaluation": None,
            "benchmarks": [],
        }

    benchmarks: list[dict[str, Any]] = []
    if not skip_bench:
        baseline_label = task_perf_baseline_label(task_id)
        for dt in dtypes:
            for bshape in bench_shapes:
                inputs, scalars = make_task_inputs(task_id, bshape, dt, seed=100)
                pending_a: list[mx.array] = []
                pending_b: list[mx.array] = []

                def _run_ref() -> Any:
                    out = _to_array_tuple(task_perf_ref(task_id, inputs, scalars), n_out)
                    pending_a.extend(out)
                    return out

                def _run_cand() -> Any:
                    out = invoke_fn(inputs, scalars)
                    pending_b.extend(out)
                    return out

                def _sync() -> None:
                    if pending_a:
                        mx.eval(*pending_a)
                        pending_a.clear()
                    if pending_b:
                        mx.eval(*pending_b)
                        pending_b.clear()

                pre_cmds = capture_raw_mem_cmds()
                pre_mem = probe_memory()
                br = run_abba_benchmark(
                    _run_ref,
                    _run_cand,
                    arm_a_meta={
                        "name": f"mlx_ref_{task['name']}",
                        "backend": "mlx_native",
                        "kernel_id": f"{task_id}_{task['name']}",
                        "shape": list(bshape),
                        "dtype": dt,
                    },
                    arm_b_meta={
                        "name": f"{arm}_{task['name']}",
                        "backend": "mlx_metal_kernel",
                        "kernel_id": f"{task_id}_{task['name']}",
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
                    pass_notes=f"Post-M3 eval ABBA ({arm}) {task_id} {task['name']} {list(bshape)} {dt}. Arm A: {baseline_label}. {THERMAL_DISCLOSURE}",
                )
                post_mem = probe_memory()
                post_cmds = capture_raw_mem_cmds()

                m_min = task_m_min_bytes(task_id, bshape, dt)
                a_med = float(br["stats"]["arm_a"]["median"])
                b_med = float(br["stats"]["arm_b"]["median"])
                a_gb_s = (m_min / (a_med * 1e-3)) / 1e9 if a_med > 0 else 0.0
                b_gb_s = (m_min / (b_med * 1e-3)) / 1e9 if b_med > 0 else 0.0
                boot_ci = bootstrap_paired_ci_95(br["arms"]["arm_a"]["raw_trial_ms"], br["arms"]["arm_b"]["raw_trial_ms"])
                run_swap_delta = float(br["memory_report"]["swap_delta_mb"])
                outer_swap_delta = post_mem.swap_used_mb - pre_mem.swap_used_mb
                swap_flagged = (
                    run_swap_delta > swap_threshold_mb
                    or outer_swap_delta > swap_threshold_mb
                    or len(br["memory_report"]["discarded_swap_runs"]) > 0
                )
                benchmarks.append(
                    {
                        "dtype": dt,
                        "shape": list(bshape),
                        "baseline_label": baseline_label,
                        "m_min_bytes": m_min,
                        "roofline": {
                            "dram_peak_gb_s": M1_PRO_DRAM_PEAK_GB_S,
                            "mlx_ref_gb_s": a_gb_s,
                            "mlx_ref_bfu_pct": (a_gb_s / M1_PRO_DRAM_PEAK_GB_S) * 100.0,
                            "candidate_gb_s": b_gb_s,
                            "candidate_bfu_pct": (b_gb_s / M1_PRO_DRAM_PEAK_GB_S) * 100.0,
                            "speedup_vs_arm_a": (a_med / b_med) if b_med > 0 else 0.0,
                        },
                        "bootstrap_95_ci": boot_ci,
                        "swap_growth_flagged": swap_flagged,
                        "swap_growth_threshold_mb": swap_threshold_mb,
                        "outer_swap_delta_mb": outer_swap_delta,
                        "raw_memory_probes": {"before": pre_cmds, "after": post_cmds},
                        "bench_result": br,
                    }
                )

    perf_passed: bool | None = None
    perf_eval: dict[str, Any] | None = None
    if not skip_bench:
        perf_passed, perf_eval = evaluate_task_perf_pass(task_id, task, benchmarks)

    return (0 if (perf_passed is not False) else 3), {
        "arm": arm,
        "task_id": task_id,
        "task_name": task["name"],
        "candidate_path": str(candidate_path),
        "thermal_gating_disclosure": THERMAL_DISCLOSURE,
        "correctness_report": correctness_report,
        "perf_passed": perf_passed,
        "perf_evaluation": perf_eval,
        "benchmarks": benchmarks,
    }


def run_kernel_lang(candidate_path: Path, task_id: str, **kw: Any) -> tuple[int, dict[str, Any]]:
    compiled = compile_file(candidate_path)
    if not compiled.ok or compiled.artifact is None:
        return 1, {
            "arm": "kernel_lang",
            "task_id": task_id,
            "stage": "compile",
            "compile_diagnostics": compiled.diagnostics_payload(),
            "correctness_report": {"passed": False, "reason": "compile_failed", "checks": []},
            "perf_passed": False,
            "benchmarks": [],
        }
    artifact = compiled.artifact
    mlx_kernel = artifact.build_mlx_kernel()
    n_out = task_output_count(task_id)

    def _invoke(inputs: tuple[mx.array, ...], scalars: dict[str, Any]) -> tuple[mx.array, ...]:
        launch = artifact.resolve_launch(inputs, scalars=scalars)
        return _to_array_tuple(mlx_kernel(**launch), n_out)

    return _run_correctness_and_bench(
        arm="kernel_lang", task_id=task_id, candidate_path=candidate_path, invoke_fn=_invoke, **kw
    )


def run_raw_msl(candidate_path: Path, task_id: str, **kw: Any) -> tuple[int, dict[str, Any]]:
    mod = _load_python_module(candidate_path, f"m2_msl_run_{task_id}")
    raw_kernel = mod.build_kernel()
    run_fn = mod.run_kernel
    n_out = task_output_count(task_id)
    call_counter = 0

    def _counting_kernel(*a: Any, **kw_in: Any) -> Any:
        nonlocal call_counter
        call_counter += 1
        return raw_kernel(*a, **kw_in)

    def _invoke(inputs: tuple[mx.array, ...], scalars: dict[str, Any]) -> tuple[mx.array, ...]:
        out = run_fn(_counting_kernel, *inputs, **scalars) if scalars else run_fn(_counting_kernel, *inputs)
        return _to_array_tuple(out, n_out)

    return _run_correctness_and_bench(
        arm="mlx_metal_kernel_raw_msl",
        task_id=task_id,
        candidate_path=candidate_path,
        invoke_fn=_invoke,
        verify_kernel_invoked=lambda: call_counter,
        **kw,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M2/Post-M3 eval compile/run verifier for both arms.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("compile-kl", "compile-msl"):
        p = sub.add_parser(name)
        p.add_argument("candidate", type=Path)
        p.add_argument("--task", required=True, choices=POST_M3_SUBSET_IDS)
        p.add_argument("--json-out", type=Path, default=None)
    for name in ("run-kl", "run-msl"):
        p = sub.add_parser(name)
        p.add_argument("candidate", type=Path)
        p.add_argument("--task", required=True, choices=POST_M3_SUBSET_IDS)
        p.add_argument("--skip-bench", action="store_true")
        p.add_argument("--warmup-iters", type=int, default=5)
        p.add_argument("--trials", type=int, default=25)
        p.add_argument("--inner-iters", type=int, default=15)
        p.add_argument("--max-thermal", choices=["nominal", "fair"], default="nominal")
        p.add_argument("--json-out", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "compile-kl":
        rc, payload = compile_kernel_lang(args.candidate, args.task)
    elif args.cmd == "compile-msl":
        rc, payload = compile_raw_msl(args.candidate, args.task)
    elif args.cmd == "run-kl":
        rc, payload = run_kernel_lang(
            args.candidate,
            args.task,
            skip_bench=args.skip_bench,
            warmup_iters=args.warmup_iters,
            trials=args.trials,
            inner_iters=args.inner_iters,
            max_thermal=args.max_thermal,
        )
    elif args.cmd == "run-msl":
        rc, payload = run_raw_msl(
            args.candidate,
            args.task,
            skip_bench=args.skip_bench,
            warmup_iters=args.warmup_iters,
            trials=args.trials,
            inner_iters=args.inner_iters,
            max_thermal=args.max_thermal,
        )
    else:
        return 2

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
