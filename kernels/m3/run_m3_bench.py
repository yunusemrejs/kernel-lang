"""M3 benchmark, autotuner vs exhaustive grid evaluation, and results/m3/ report generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from harness.bench import collect_versions, get_git_commit, load_machine_info, run_abba_benchmark
from harness.contract import load_and_validate_contract
from harness.memory import probe_memory
from harness.report import write_report
from harness.stats import fmt_trunc
from harness.thermal import THERMAL_DISCLOSURE
from kernels.baselines import check_allclose, ensure_metal_device, make_inputs, softmax_last_axis
from lang import (
    DEFAULT_SOFTMAX_TUNE_CONFIG,
    KernelConfigEvaluator,
    TuneConfig,
    TuneSpace,
    autotune_kernel,
    compare_autotuner_vs_grid,
    compile_file,
    evaluate_exhaustive_grid,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "m3"
M1_PRO_DRAM_PEAK_GB_S = 200.0

TEST_SHAPES: list[tuple[int, int]] = [
    (1, 1),
    (1, 7),
    (3, 15),
    (1, 13),
    (7, 31),
    (5, 33),
    (17, 257),
    (63, 129),
    (256, 1024),
    (512, 4096),
    (1024, 4096),
]


def _cfg_str(d: dict[str, Any]) -> str:
    return f"tg={d['tg_size']}, u={d['unroll']}, cache={d['tg_cache_elems']}"


def _bfu(m_min_bytes: int, med_ms: float) -> tuple[float, float]:
    gb_s = (m_min_bytes / (med_ms * 1e-3)) / 1e9 if med_ms > 0 else 0.0
    return gb_s, (gb_s / M1_PRO_DRAM_PEAK_GB_S) * 100.0


def _run_correctness_suite(kernel_path: Path, cfg: TuneConfig | None = None) -> dict[str, Any]:
    contract = load_and_validate_contract()
    compiled = compile_file(kernel_path, tune_config=cfg)
    assert compiled.ok and compiled.artifact is not None
    kern = compiled.artifact.build_mlx_kernel()

    checks: list[dict[str, Any]] = []
    all_ok = True
    for dt in ("fp32", "fp16", "bf16"):
        for idx, shape in enumerate(TEST_SHAPES):
            (x,) = make_inputs(shape, dtype=dt, seed=idx)
            out = kern(**compiled.artifact.resolve_launch([x]))[0]
            exp = mx.softmax(x.astype(mx.float32), axis=-1).astype(x.dtype)
            mx.eval(out, exp)
            res = check_allclose(
                out,
                np.asarray(exp.astype(mx.float32), dtype=np.float32),
                dt,
                contract,
                reduction_k=shape[-1],
            )
            if not res.passed:
                all_ok = False
            checks.append(
                {
                    "dtype": dt,
                    "shape": list(shape),
                    "passed": res.passed,
                    "max_abs_err": res.max_abs_err,
                    "atol": res.atol,
                    "rtol": res.rtol,
                }
            )
    return {
        "kernel": compiled.artifact.name,
        "kernel_file": str(kernel_path.relative_to(REPO_ROOT)),
        "tune_config": (cfg or compiled.artifact.tune_config).to_dict(),
        "passed": all_ok,
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "total_checks": len(checks),
        "max_abs_err_fp32": max(c["max_abs_err"] for c in checks if c["dtype"] == "fp32"),
        "max_abs_err_fp16": max(c["max_abs_err"] for c in checks if c["dtype"] == "fp16"),
        "max_abs_err_bf16": max(c["max_abs_err"] for c in checks if c["dtype"] == "bf16"),
        "checks": checks,
    }


def _render_grid_md(payload: dict[str, Any]) -> str:
    cmp = payload["comparison"]
    at = payload["autotuner"]
    gr = payload["exhaustive_grid"]
    lines = [
        f"# M3 Autotuner vs Exhaustive Grid (`{payload['dtype']}`, shape `{payload['shape']}`)",
        "",
        f"> {THERMAL_DISCLOSURE}",
        "",
        "## Headline Metrics",
        "",
        f"- **Kernel:** `{payload['kernel_file']}` (`{payload['dtype']}`, shape `{payload['shape']}`)",
        f"- **Search Space:** `{gr['total_configs']}` configs (`tg_size={gr['search_space']['tg_sizes']}`, `unroll={gr['search_space']['unrolls']}`, `tg_cache_elems={gr['search_space']['tg_cache_options']}`)",
        f"- **Autotuner Algorithm:** `{at['algorithm']}`",
        f"- **Autotuner Evaluations:** `{cmp['autotuner_unique_evals']} / {cmp['total_grid_configs']}` configs (`{fmt_trunc(cmp['eval_fraction_pct'], 2)}%` of grid, `{fmt_trunc(at['search_eval_speedup'], 2)}x` fewer configs)",
        f"- **Default Config:** `{_cfg_str(cmp['default_config'])}` -> `{fmt_trunc(cmp['grid_default_ms'], 4)} ms` (rank `#{cmp['grid_rank_of_default']}/{cmp['total_grid_configs']}`)",
        f"- **Autotuner Winner:** `{_cfg_str(cmp['autotuner_config'])}` -> `{fmt_trunc(cmp['grid_autotuner_ms'], 4)} ms` (rank `#{cmp['grid_rank_of_autotuner']}/{cmp['total_grid_configs']}`)",
        f"- **Grid Optimum:** `{_cfg_str(cmp['grid_optimum_config'])}` -> `{fmt_trunc(cmp['grid_optimum_ms'], 4)} ms` (exact match: `{cmp['exact_optimum_match']}`)",
        f"- **Autotuner % of Grid Optimum:** **`{fmt_trunc(cmp['pct_of_grid_optimum'], 2)}%`**",
        f"- **Gain over Default (Grid Table):** **`{fmt_trunc(cmp['gain_over_default_pct'], 2)}%`** latency reduction (**`{fmt_trunc(cmp['speedup_over_default'], 4)}x`** speedup)",
        "",
        "## Memory Pressure, Swap Usage & Thermal Gating",
        "",
        f"- **Autotuner phase:** memory free `{at['memory_before']['memory_pressure_free_pct']}%` (`{at['memory_before']['memory_pressure_level']}`) -> `{at['memory_after']['memory_pressure_free_pct']}%` (`{at['memory_after']['memory_pressure_level']}`), swap `{fmt_trunc(at['memory_before']['swap_used_mb'], 2)}` -> `{fmt_trunc(at['memory_after']['swap_used_mb'], 2)} MB` (delta `{fmt_trunc(at['swap_delta_mb'], 2)} MB`), thermal max `{at['max_observed_thermal_state']}`, discarded thermal trials `{at['discarded_thermal_trials']}`.",
        f"- **Exhaustive grid phase:** memory free `{gr['memory_before']['memory_pressure_free_pct']}%` (`{gr['memory_before']['memory_pressure_level']}`) -> `{gr['memory_after']['memory_pressure_free_pct']}%` (`{gr['memory_after']['memory_pressure_level']}`), swap `{fmt_trunc(gr['memory_before']['swap_used_mb'], 2)}` -> `{fmt_trunc(gr['memory_after']['swap_used_mb'], 2)} MB` (delta `{fmt_trunc(gr['swap_delta_mb'], 2)} MB`), thermal max `{gr['max_observed_thermal_state']}`, discarded thermal trials `{gr['discarded_thermal_trials']}`.",
        "",
        "## Top 10 & Bottom 5 Exhaustive Grid Configurations",
        "",
        "| Rank | Config | Med (ms) | Mean (ms) | Std (ms) | GB/s | BFU (%) | Correct | Tag |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |",
    ]

    ranked = gr["ranked_results"]
    indices = list(range(min(10, len(ranked))))
    for idx in range(max(10, len(ranked) - 5), len(ranked)):
        if idx not in indices:
            indices.append(idx)
    # Also ensure default config is shown
    def_idx = cmp["grid_rank_of_default"] - 1
    if def_idx not in indices:
        indices.append(def_idx)
        indices.sort()

    for idx in indices:
        r = ranked[idx]
        tags: list[str] = []
        if idx == 0:
            tags.append("GRID_OPT")
        if r["config"] == cmp["autotuner_config"]:
            tags.append("AUTOTUNER")
        if r["config"] == cmp["default_config"]:
            tags.append("DEFAULT")
        lines.append(
            f"| `#{idx + 1}` | `{_cfg_str(r['config'])}` | `{fmt_trunc(r['median_ms'], 4)}` | "
            f"`{fmt_trunc(r['mean_ms'], 4)}` | `{fmt_trunc(r['std_ms'], 4)}` | "
            f"`{fmt_trunc(r['gb_s'], 2)}` | `{fmt_trunc(r['bfu_pct'], 2)}%` | "
            f"`{r['correctness_passed']}` | `{', '.join(tags) or '-'}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _run_abba_pair(
    name_a: str,
    backend_a: str,
    fn_a: Any,
    name_b: str,
    backend_b: str,
    fn_b: Any,
    *,
    shape: tuple[int, int],
    dtype: str,
    json_path: Path,
    md_path: Path,
    notes: str,
    trials: int = 25,
    inner_iters: int = 20,
    warmup_iters: int = 10,
) -> dict[str, Any]:
    pending_a: list[mx.array] = []
    pending_b: list[mx.array] = []

    def _run_a() -> Any:
        out = fn_a()
        pending_a.append(out)
        return out

    def _run_b() -> Any:
        out = fn_b()
        pending_b.append(out)
        return out

    def _sync() -> None:
        if pending_a:
            mx.eval(*pending_a)
            pending_a.clear()
        if pending_b:
            mx.eval(*pending_b)
            pending_b.clear()

    res = run_abba_benchmark(
        _run_a,
        _run_b,
        arm_a_meta={"name": name_a, "backend": backend_a, "kernel_id": "softmax", "shape": list(shape), "dtype": dtype},
        arm_b_meta={"name": name_b, "backend": backend_b, "kernel_id": "softmax", "shape": list(shape), "dtype": dtype},
        sync_fn=_sync,
        warmup_iters=warmup_iters,
        trials=trials,
        inner_iters=inner_iters,
        max_allowed_thermal_state="nominal",
        correctness_passed=True,
        pass_notes=f"{notes} {THERMAL_DISCLOSURE}",
    )
    write_report(res, json_path, md_path)
    return res


def run_all() -> dict[str, Any]:
    ensure_metal_device()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    softmax_path = REPO_ROOT / "kernels/m3/softmax.x"
    tiled_softmax_path = REPO_ROOT / "kernels/m3/tiled_softmax.x"

    # 1. Correctness sweep across all 3 dtypes x 11 shapes
    corr_softmax_default = _run_correctness_suite(softmax_path, DEFAULT_SOFTMAX_TUNE_CONFIG)
    corr_softmax_cached = _run_correctness_suite(
        softmax_path, TuneConfig(tg_size=512, unroll=4, tg_cache_elems=4096)
    )
    corr_tiled_softmax = _run_correctness_suite(tiled_softmax_path)
    assert corr_softmax_default["passed"]
    assert corr_softmax_cached["passed"]
    assert corr_tiled_softmax["passed"]

    compiled_softmax = compile_file(softmax_path)
    assert compiled_softmax.ok and compiled_softmax.artifact is not None
    space = TuneSpace()

    cases = [
        ("fp32", (2048, 4096), 4),
        ("fp16", (4096, 4096), 2),
    ]

    case_reports: dict[str, Any] = {}
    for dtype, shape, bpe in cases:
        print(f"\n=== M3 Autotuner + Exhaustive Grid: {dtype} {shape} ===")
        (x,) = make_inputs(shape, dtype=dtype, seed=100)
        ref = mx.softmax(x.astype(mx.float32), axis=-1).astype(x.dtype)
        mx.eval(ref)
        ref_np = np.asarray(ref.astype(mx.float32), dtype=np.float32)
        m_min = 2 * shape[0] * shape[1] * bpe

        evaluator = KernelConfigEvaluator(
            compiled_softmax.artifact,
            [x],
            ref_np,
            dtype=dtype,
            m_min_bytes=m_min,
            reduction_k=shape[-1],
        )
        eval_cb = lambda cfg, w, tr, it: evaluator.evaluate(
            cfg, warmup_iters=w, trials=tr, inner_iters=it
        )
        batch_cb = lambda cfgs, w, tr, it: evaluator.evaluate_interleaved(
            cfgs, warmup_iters=w, trials=tr, inner_iters=it, shuffle_seed=42
        )

        # Run autotuner FIRST, then exhaustive grid independently (both temporally interleaved)
        at_res = autotune_kernel(
            eval_cb,
            space,
            stage1_warmup=2,
            stage1_trials=5,
            stage1_inner_iters=10,
            confirm_top_k=4,
            confirm_warmup=2,
            confirm_trials=7,
            confirm_inner_iters=10,
            batch_eval_fn=batch_cb,
        )
        grid_res = evaluate_exhaustive_grid(
            eval_cb,
            space,
            warmup_iters=2,
            trials=7,
            inner_iters=10,
            shuffle_seed=42,
            batch_eval_fn=batch_cb,
        )
        cmp_res = compare_autotuner_vs_grid(at_res, grid_res)

        grid_payload = {
            "contract_version": "0.2",
            "git_commit": get_git_commit(),
            "versions": collect_versions(),
            "machine": load_machine_info(),
            "kernel_file": "kernels/m3/softmax.x",
            "dtype": dtype,
            "shape": list(shape),
            "m_min_bytes": m_min,
            "thermal_gating_disclosure": THERMAL_DISCLOSURE,
            "autotuner": at_res,
            "exhaustive_grid": grid_res,
            "comparison": cmp_res,
        }
        grid_json = RESULTS_DIR / f"autotuner_grid_{dtype}.json"
        grid_md = RESULTS_DIR / f"autotuner_grid_{dtype}.md"
        grid_json.write_text(json.dumps(grid_payload, indent=2) + "\n", encoding="utf-8")
        grid_md.write_text(_render_grid_md(grid_payload), encoding="utf-8")

        print(
            f"  Autotuner: {_cfg_str(cmp_res['autotuner_config'])} "
            f"(evals={cmp_res['autotuner_unique_evals']}/{cmp_res['total_grid_configs']}) | "
            f"Grid opt: {_cfg_str(cmp_res['grid_optimum_config'])} | "
            f"% of opt: {fmt_trunc(cmp_res['pct_of_grid_optimum'], 2)}% | "
            f"Gain vs default: {fmt_trunc(cmp_res['gain_over_default_pct'], 2)}% "
            f"({fmt_trunc(cmp_res['speedup_over_default'], 4)}x)"
        )

        # ABBA 1: Default config vs Autotuner winner (25 trials, Student-t 95% CI)
        def_cfg = TuneConfig(**cmp_res["default_config"])
        tuned_cfg = TuneConfig(**cmp_res["autotuner_config"])
        def_art = compiled_softmax.artifact.with_tune_config(def_cfg)
        tuned_art = compiled_softmax.artifact.with_tune_config(tuned_cfg)
        def_kern = def_art.build_mlx_kernel()
        tuned_kern = tuned_art.build_mlx_kernel()
        def_launch = def_art.resolve_launch([x])
        tuned_launch = tuned_art.resolve_launch([x])

        abba_def_vs_tuned = _run_abba_pair(
            f"softmax_default_{_cfg_str(cmp_res['default_config'])}",
            "mlx_metal_kernel",
            lambda: def_kern(**def_launch)[0],
            f"softmax_tuned_{_cfg_str(cmp_res['autotuner_config'])}",
            "mlx_metal_kernel",
            lambda: tuned_kern(**tuned_launch)[0],
            shape=shape,
            dtype=dtype,
            json_path=RESULTS_DIR / f"softmax_default_vs_tuned_{dtype}.json",
            md_path=RESULTS_DIR / f"softmax_default_vs_tuned_{dtype}.md",
            notes=f"M3 ABBA Default vs Autotuner winner for softmax {dtype} {list(shape)}.",
        )

        # ABBA 2: Native MLX mx.softmax vs Autotuner winner (25 trials, Student-t 95% CI)
        abba_mlx_vs_tuned = _run_abba_pair(
            "mlx_native_softmax",
            "mlx_native",
            lambda: softmax_last_axis(x),
            f"kernel_lang_softmax_tuned_{_cfg_str(cmp_res['autotuner_config'])}",
            "mlx_metal_kernel",
            lambda: tuned_kern(**tuned_launch)[0],
            shape=shape,
            dtype=dtype,
            json_path=RESULTS_DIR / f"softmax_mlx_vs_tuned_{dtype}.json",
            md_path=RESULTS_DIR / f"softmax_mlx_vs_tuned_{dtype}.md",
            notes=f"M3 ABBA Native mx.softmax vs Autotuned kernel-lang softmax {dtype} {list(shape)}.",
        )

        # ABBA 3: Grid optimum vs Autotuner winner (always written so files stay fresh)
        opt_cfg = TuneConfig(**cmp_res["grid_optimum_config"])
        opt_art = compiled_softmax.artifact.with_tune_config(opt_cfg)
        opt_kern = opt_art.build_mlx_kernel()
        opt_launch = opt_art.resolve_launch([x])
        abba_opt_vs_tuned = _run_abba_pair(
            f"softmax_grid_opt_{_cfg_str(cmp_res['grid_optimum_config'])}",
            "mlx_metal_kernel",
            lambda: opt_kern(**opt_launch)[0],
            f"softmax_tuned_{_cfg_str(cmp_res['autotuner_config'])}",
            "mlx_metal_kernel",
            lambda: tuned_kern(**tuned_launch)[0],
            shape=shape,
            dtype=dtype,
            json_path=RESULTS_DIR / f"softmax_gridopt_vs_tuned_{dtype}.json",
            md_path=RESULTS_DIR / f"softmax_gridopt_vs_tuned_{dtype}.md",
            notes=f"M3 ABBA Grid Optimum vs Autotuner winner for softmax {dtype} {list(shape)} (exact_match={cmp_res['exact_optimum_match']}).",
        )

        def_med = float(abba_def_vs_tuned["stats"]["arm_a"]["median"])
        tuned_med = float(abba_def_vs_tuned["stats"]["arm_b"]["median"])
        mlx_med = float(abba_mlx_vs_tuned["stats"]["arm_a"]["median"])
        tuned_med_vs_mlx = float(abba_mlx_vs_tuned["stats"]["arm_b"]["median"])

        case_reports[dtype] = {
            "shape": list(shape),
            "m_min_bytes": m_min,
            "comparison": cmp_res,
            "abba_default_vs_tuned": {
                "default_med_ms": def_med,
                "tuned_med_ms": tuned_med,
                "speedup_median": def_med / tuned_med if tuned_med > 0 else 1.0,
                "gain_median_pct": ((def_med - tuned_med) / def_med) * 100.0 if def_med > 0 else 0.0,
                "paired_diff_pct": abba_def_vs_tuned["stats"]["paired_diff"]["pct_diff"],
                "ci_95_pct": [
                    abba_def_vs_tuned["stats"]["paired_diff"]["ci_95_pct_low"],
                    abba_def_vs_tuned["stats"]["paired_diff"]["ci_95_pct_high"],
                ],
                "tuned_gb_s": _bfu(m_min, tuned_med)[0],
                "tuned_bfu_pct": _bfu(m_min, tuned_med)[1],
                "memory_report": abba_def_vs_tuned["memory_report"],
                "thermal_max": abba_def_vs_tuned["thermal_report"]["max_observed_state"],
                "report_json": f"softmax_default_vs_tuned_{dtype}.json",
                "report_md": f"softmax_default_vs_tuned_{dtype}.md",
            },
            "abba_mlx_vs_tuned": {
                "mlx_med_ms": mlx_med,
                "tuned_med_ms": tuned_med_vs_mlx,
                "mlx_gb_s": _bfu(m_min, mlx_med)[0],
                "mlx_bfu_pct": _bfu(m_min, mlx_med)[1],
                "tuned_gb_s": _bfu(m_min, tuned_med_vs_mlx)[0],
                "tuned_bfu_pct": _bfu(m_min, tuned_med_vs_mlx)[1],
                "paired_diff_pct": abba_mlx_vs_tuned["stats"]["paired_diff"]["pct_diff"],
                "ci_95_pct": [
                    abba_mlx_vs_tuned["stats"]["paired_diff"]["ci_95_pct_low"],
                    abba_mlx_vs_tuned["stats"]["paired_diff"]["ci_95_pct_high"],
                ],
                "memory_report": abba_mlx_vs_tuned["memory_report"],
                "thermal_max": abba_mlx_vs_tuned["thermal_report"]["max_observed_state"],
                "report_json": f"softmax_mlx_vs_tuned_{dtype}.json",
                "report_md": f"softmax_mlx_vs_tuned_{dtype}.md",
            },
            "abba_gridopt_vs_tuned": (
                {
                    "gridopt_med_ms": abba_opt_vs_tuned["stats"]["arm_a"]["median"],
                    "tuned_med_ms": abba_opt_vs_tuned["stats"]["arm_b"]["median"],
                    "paired_diff_pct": abba_opt_vs_tuned["stats"]["paired_diff"]["pct_diff"],
                    "ci_95_pct": [
                        abba_opt_vs_tuned["stats"]["paired_diff"]["ci_95_pct_low"],
                        abba_opt_vs_tuned["stats"]["paired_diff"]["ci_95_pct_high"],
                    ],
                    "report_json": f"softmax_gridopt_vs_tuned_{dtype}.json",
                    "report_md": f"softmax_gridopt_vs_tuned_{dtype}.md",
                }
                if abba_opt_vs_tuned is not None
                else None
            ),
            "grid_report_json": f"autotuner_grid_{dtype}.json",
            "grid_report_md": f"autotuner_grid_{dtype}.md",
        }

    # 3. Also benchmark explicit tiled_softmax.x vs native mx.softmax on fp32 (2048, 4096)
    print("\n=== M3 Explicit tiled_softmax.x ABBA Benchmark: fp32 (2048, 4096) ===")
    compiled_tiled = compile_file(tiled_softmax_path, tune_config=TuneConfig(tg_size=256, unroll=4, tg_cache_elems=0))
    assert compiled_tiled.ok and compiled_tiled.artifact is not None
    tiled_kern = compiled_tiled.artifact.build_mlx_kernel()
    t_shape = (2048, 4096)
    (x_t,) = make_inputs(t_shape, dtype="fp32", seed=100)
    tiled_launch = compiled_tiled.artifact.resolve_launch([x_t])
    abba_tiled = _run_abba_pair(
        "mlx_native_softmax",
        "mlx_native",
        lambda: softmax_last_axis(x_t),
        "kernel_lang_tiled_softmax",
        "mlx_metal_kernel",
        lambda: tiled_kern(**tiled_launch)[0],
        shape=t_shape,
        dtype="fp32",
        json_path=RESULTS_DIR / "tiled_softmax_fp32.json",
        md_path=RESULTS_DIR / "tiled_softmax_fp32.md",
        notes="M3 ABBA Native mx.softmax vs explicit tiled/shared-memory tiled_softmax.x fp32 [2048, 4096].",
    )
    t_m_min = 2 * t_shape[0] * t_shape[1] * 4
    tiled_med = float(abba_tiled["stats"]["arm_b"]["median"])
    tiled_summary = {
        "shape": list(t_shape),
        "dtype": "fp32",
        "mlx_med_ms": float(abba_tiled["stats"]["arm_a"]["median"]),
        "tiled_med_ms": tiled_med,
        "tiled_gb_s": _bfu(t_m_min, tiled_med)[0],
        "tiled_bfu_pct": _bfu(t_m_min, tiled_med)[1],
        "paired_diff_pct": abba_tiled["stats"]["paired_diff"]["pct_diff"],
        "ci_95_pct": [
            abba_tiled["stats"]["paired_diff"]["ci_95_pct_low"],
            abba_tiled["stats"]["paired_diff"]["ci_95_pct_high"],
        ],
        "memory_report": abba_tiled["memory_report"],
        "thermal_max": abba_tiled["thermal_report"]["max_observed_state"],
        "report_json": "tiled_softmax_fp32.json",
        "report_md": "tiled_softmax_fp32.md",
    }

    summary = {
        "contract_version": "0.2",
        "milestone": "M3",
        "git_commit": get_git_commit(),
        "versions": collect_versions(),
        "machine": load_machine_info(),
        "thermal_gating_disclosure": THERMAL_DISCLOSURE,
        "correctness": {
            "softmax_default": {k: v for k, v in corr_softmax_default.items() if k != "checks"},
            "softmax_tg_cached": {k: v for k, v in corr_softmax_cached.items() if k != "checks"},
            "tiled_softmax": {k: v for k, v in corr_tiled_softmax.items() if k != "checks"},
        },
        "cases": case_reports,
        "tiled_softmax_bench": tiled_summary,
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "summary.md").write_text(_render_summary_md(summary), encoding="utf-8")
    return summary


def _render_summary_md(summary: dict[str, Any]) -> str:
    lines = [
        "# M3 Checkpoint Summary (`results/m3/`)",
        "",
        f"> {summary['thermal_gating_disclosure']}",
        "",
        "## Scope Delivered",
        "",
        "1. **Tiles & Threadgroup Memory (`lang/lexer.py`, `lang/parser.py`, `lang/ast.py`, `lang/ir.py`, `lang/ir_m3.py`, `lang/codegen_m3.py`, `lang/codegen_msl.py`):**",
        "   - Language constructs: `shared buf: tensor<T>[N];`, `barrier();`, cooperative `for c in 0..N { ... }`, tiled `for t in tile(0..N, TILE) { ... }`, `tile_load(...)`, `tile_store(...)`.",
        "   - Contract v0.2 IR ops emitted & validated: `tg_alloc`, `tg_load`, `tg_store`, `tg_barrier`, `tile_load`, `tile_store`, `for_begin`, `for_end`, with Apple7 32 KB threadgroup SRAM enforcement (`KLE0112`, reserving 256 B for internal reduction scratch) and race-free `_tg_broadcast` separation.",
        "2. **Softmax (`kernels/m3/softmax.x`, `kernels/m3/tiled_softmax.x`, `kernels/m3/softmax_ref.py`):**",
        "   - Both canonical tunable softmax (`softmax.x`, supporting optional 16 KB threadgroup-SRAM single-DRAM-read row caching) and explicit tiled/shared-memory softmax (`tiled_softmax.x`) verified across `fp32`, `fp16`, `bf16` and 11 odd/sub-threadgroup/large shapes.",
        "3. **Autotuner Checked Against Exhaustive Grid (`lang/autotuner.py`, `lang/cli.py:tune`):**",
        "   - Multi-basin bracketed coordinate search with top-K confirmation racing over a 48-config Apple7 search space (`6 tg_size x 4 unroll x 2 tg_cache_elems`), checked against the full shuffled 48-config exhaustive grid and verified via Contract v0.2 25-trial ABBA Student-$t$ 95% CIs.",
        "",
        "## Correctness Summary (33/33 Shape/Dtype Checks per Kernel)",
        "",
        "| Kernel | TuneConfig | Checks Passed | Max Abs Err (`fp32`) | Max Abs Err (`fp16`) | Max Abs Err (`bf16`) |",
        "| --- | --- | :---: | ---: | ---: | ---: |",
    ]
    for key in ("softmax_default", "softmax_tg_cached", "tiled_softmax"):
        c = summary["correctness"][key]
        lines.append(
            f"| `{c['kernel']}` (`{c['kernel_file']}`) | `{_cfg_str(c['tune_config'])}` | "
            f"`{c['passed_checks']}/{c['total_checks']}` | `{c['max_abs_err_fp32']:.3e}` | "
            f"`{c['max_abs_err_fp16']:.3e}` | `{c['max_abs_err_bf16']:.3e}` |"
        )

    lines.extend(
        [
            "",
            "## Autotuner vs Exhaustive Grid (48-Config Search Space)",
            "",
            "| Dtype | Shape | Evals Used | Default Config | Autotuner Winner | Grid Optimum | Autotuner % of Grid Opt | Gain vs Default (Grid) | Gain vs Default (ABBA 25-Trial, 95% CI) | Report |",
            "| --- | --- | :---: | --- | --- | --- | ---: | ---: | --- | --- |",
        ]
    )
    for dt, rep in summary["cases"].items():
        cmp = rep["comparison"]
        ab = rep["abba_default_vs_tuned"]
        lines.append(
            f"| `{dt}` | `{rep['shape']}` | `{cmp['autotuner_unique_evals']}/{cmp['total_grid_configs']}` "
            f"(`{fmt_trunc(cmp['eval_fraction_pct'], 1)}%`) | `{_cfg_str(cmp['default_config'])}` | "
            f"`{_cfg_str(cmp['autotuner_config'])}` (`#{cmp['grid_rank_of_autotuner']}`) | "
            f"`{_cfg_str(cmp['grid_optimum_config'])}` | **`{fmt_trunc(cmp['pct_of_grid_optimum'], 2)}%`** | "
            f"**`{fmt_trunc(cmp['gain_over_default_pct'], 2)}%`** (`{fmt_trunc(cmp['speedup_over_default'], 4)}x`) | "
            f"`{fmt_trunc(ab['paired_diff_pct'], 2)}%` (`[{fmt_trunc(ab['ci_95_pct'][0], 2)}%, {fmt_trunc(ab['ci_95_pct'][1], 2)}%]`, med `{fmt_trunc(ab['speedup_median'], 4)}x`) | "
            f"[`{rep['grid_report_md']}`](./{rep['grid_report_md']}) |"
        )

    lines.extend(
        [
            "",
            "## Native MLX (`mx.softmax`) vs Autotuned `kernel-lang` Softmax & Roofline (`B_peak = 200 GB/s`)",
            "",
            "| Kernel | Dtype | Shape | MLX Native Med (ms) | KL Med (ms) | Paired Diff (%) | 95% CI (%) | MLX BFU (%) | KL GB/s (BFU %) | Mem Free % (B->A) | Swap Delta (MB) | Thermal | Report |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | :---: | ---: | :---: | --- |",
        ]
    )
    for dt, rep in summary["cases"].items():
        ab = rep["abba_mlx_vs_tuned"]
        mem = ab["memory_report"]
        lines.append(
            f"| `softmax.x` (tuned) | `{dt}` | `{rep['shape']}` | `{fmt_trunc(ab['mlx_med_ms'], 4)}` | "
            f"`{fmt_trunc(ab['tuned_med_ms'], 4)}` | `{fmt_trunc(ab['paired_diff_pct'], 4)}%` | "
            f"`[{fmt_trunc(ab['ci_95_pct'][0], 4)}%, {fmt_trunc(ab['ci_95_pct'][1], 4)}%]` | "
            f"`{fmt_trunc(ab['mlx_bfu_pct'], 2)}%` | `{fmt_trunc(ab['tuned_gb_s'], 2)}` (`{fmt_trunc(ab['tuned_bfu_pct'], 2)}%`) | "
            f"`{mem['memory_pressure_free_pct_before']}%->{mem['memory_pressure_free_pct_after']}%` | "
            f"`{fmt_trunc(mem['swap_delta_mb'], 2)}` | `{ab['thermal_max']}` | "
            f"[`{ab['report_md']}`](./{ab['report_md']}) |"
        )

    ts = summary["tiled_softmax_bench"]
    tmem = ts["memory_report"]
    lines.append(
        f"| `tiled_softmax.x` | `{ts['dtype']}` | `{ts['shape']}` | `{fmt_trunc(ts['mlx_med_ms'], 4)}` | "
        f"`{fmt_trunc(ts['tiled_med_ms'], 4)}` | `{fmt_trunc(ts['paired_diff_pct'], 4)}%` | "
        f"`[{fmt_trunc(ts['ci_95_pct'][0], 4)}%, {fmt_trunc(ts['ci_95_pct'][1], 4)}%]` | "
        f"`-` | `{fmt_trunc(ts['tiled_gb_s'], 2)}` (`{fmt_trunc(ts['tiled_bfu_pct'], 2)}%`) | "
        f"`{tmem['memory_pressure_free_pct_before']}%->{tmem['memory_pressure_free_pct_after']}%` | "
        f"`{fmt_trunc(tmem['swap_delta_mb'], 2)}` | `{ts['thermal_max']}` | "
        f"[`{ts['report_md']}`](./{ts['report_md']}) |"
    )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    run_all()
