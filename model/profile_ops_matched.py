"""Matched per-op Metal MUL_MAT (llama.cpp test-backend-ops) vs MLX quantized_matmul profiler."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from harness.stats import summarize_series  # noqa: E402
from model.telemetry import (  # noqa: E402
    M1_PRO_SPECS,
    QWEN35_9B_PROJECTION_SHAPES,
    capture_system_telemetry,
    compute_roofline,
    ensure_clean_site_packages_import,
    evaluate_run_flags,
    summarize_telemetry_delta,
    wait_for_thermal_nominal,
)

TEST_BACKEND_OPS_BIN = _REPO_ROOT / "tmp" / "llama.cpp" / "build_clt" / "bin" / "test-backend-ops"
GGML_OP_MUL_MAT = 28
GGML_TYPES: dict[str, int] = {
    "F32": 0,
    "Q4_0": 2,
    "Q4_K": 12,
}
# Exact bytes per weight element for quantized blocks
GGML_BYTES_PER_WEIGHT: dict[str, float] = {
    "Q4_0": 18.0 / 32.0,    # 4.50 bpw
    "Q4_K": 144.0 / 256.0,  # 4.50 bpw
}

_PERF_LINE_RE = re.compile(
    r"MUL_MAT\(name=([^,\)]+),.*?\):\s+(\d+)\s+runs\s+-\s+([0-9.]+)\s+us/run\s+-\s+(\d+)\s+kB/run\s+-\s+([0-9.]+)\s+GB/s"
)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _write_ops_test_file(
    path: Path,
    quant_type: str,
    m_tokens: int,
    shapes: list[dict[str, Any]],
) -> None:
    """Write a test-backend-ops --test-file for MUL_MAT(quant_type[K, N], F32[K, M]) -> F32[N, M]."""
    q_enum = GGML_TYPES[quant_type]
    f32_enum = GGML_TYPES["F32"]
    lines: list[str] = []
    for sh in shapes:
        k = int(sh["k"])
        n = int(sh["n"])
        case_name = f"{quant_type.lower()}_{sh['name']}_m{m_tokens}"
        # op dst_type ne0 ne1 ne2 ne3 n_op_params n_src [src0_type ne(4) nb(4)] [src1_type ne(4) nb(4)] name
        line = (
            f"{GGML_OP_MUL_MAT} {f32_enum} {n} {m_tokens} 1 1 0 2 "
            f"{q_enum} {k} {n} 1 1 0 0 0 0 "
            f"{f32_enum} {k} {m_tokens} 1 1 0 0 0 0 "
            f"{case_name}"
        )
        lines.append(line)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_test_backend_ops_stdout(stdout: str) -> dict[str, dict[str, Any]]:
    clean = _ANSI_RE.sub("", stdout)
    parsed: dict[str, dict[str, Any]] = {}
    for ln in clean.splitlines():
        m = _PERF_LINE_RE.search(ln)
        if m:
            case_name = m.group(1)
            parsed[case_name] = {
                "runs": int(m.group(2)),
                "us_per_run": float(m.group(3)),
                "kb_per_run": int(m.group(4)),
                "reported_gib_s": float(m.group(5)),
            }
    return parsed


def run_llama_backend_ops_perf(
    quant_types: list[str] = ("Q4_0", "Q4_K"),
    token_counts: list[int] = (1024, 8192),
    trials: int = 5,
    shapes: list[dict[str, Any]] | None = None,
    partial_out: Path | None = None,
    settle_thermal: bool = True,
    resume_partial: bool = False,
) -> dict[str, Any]:
    """Run llama.cpp test-backend-ops perf on MTL0 across Qwen3.5-9B projection shapes."""
    if not TEST_BACKEND_OPS_BIN.exists():
        raise FileNotFoundError(f"Missing test-backend-ops binary: {TEST_BACKEND_OPS_BIN}")

    shape_list = shapes or QWEN35_9B_PROJECTION_SHAPES
    expected_shape_names = {sh["name"] for sh in shape_list}
    overall_before = capture_system_telemetry(_REPO_ROOT)
    results_by_quant: dict[str, Any] = {}
    trial_logs: list[dict[str, Any]] = []

    if resume_partial and partial_out is not None and partial_out.exists():
        try:
            prev = json.loads(partial_out.read_text(encoding="utf-8"))
            prev_ops = prev.get("llama_backend_ops") or {}
            prev_logs = prev.get("trial_logs") or []
            if isinstance(prev_ops, dict):
                results_by_quant = prev_ops
            if isinstance(prev_logs, list):
                trial_logs = prev_logs
        except (OSError, json.JSONDecodeError):
            pass

    for qtype in quant_types:
        results_by_quant.setdefault(qtype, {})
        for m_tok in token_counts:
            mk = f"m{m_tok}"
            existing_cfg = results_by_quant[qtype].get(mk)
            if (
                resume_partial
                and isinstance(existing_cfg, dict)
                and expected_shape_names.issubset(set((existing_cfg.get("shapes") or {}).keys()))
            ):
                print(
                    f"  [llama test-backend-ops {qtype} M={m_tok}] reusing completed partial "
                    f"({len(existing_cfg['shapes'])} shapes from {partial_out.name})",
                    flush=True,
                )
                continue
            test_file = _REPO_ROOT / "tmp" / f"ops_{qtype.lower()}_m{m_tok}.txt"
            _write_ops_test_file(test_file, qtype, m_tok, shape_list)

            per_shape_trials: dict[str, list[dict[str, Any]]] = {sh["name"]: [] for sh in shape_list}
            per_shape_flagged: dict[str, list[dict[str, Any]]] = {sh["name"]: [] for sh in shape_list}

            for trial_idx in range(trials):
                if settle_thermal:
                    wait_for_thermal_nominal(max_wait_s=45.0, poll_s=5.0, repo_root=_REPO_ROOT)
                before = capture_system_telemetry(_REPO_ROOT)
                cmd = [
                    str(TEST_BACKEND_OPS_BIN),
                    "perf",
                    "-b",
                    "MTL0",
                    "--test-file",
                    str(test_file),
                ]
                proc = subprocess.run(
                    cmd,
                    cwd=str(_REPO_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=600,
                    check=False,
                )
                after = capture_system_telemetry(_REPO_ROOT)
                delta = summarize_telemetry_delta(before, after)
                flags = evaluate_run_flags(delta)
                parsed = _parse_test_backend_ops_stdout(proc.stdout)

                kernels_used = sorted(
                    {
                        ln.strip()
                        for ln in (proc.stdout + "\n" + proc.stderr).splitlines()
                        if "kernel_mul_mm" in ln and "loaded " in ln
                    }
                )
                trial_logs.append(
                    {
                        "quant": qtype,
                        "m_tokens": m_tok,
                        "trial": trial_idx,
                        "returncode": proc.returncode,
                        "parsed_count": len(parsed),
                        "telemetry_summary": delta,
                        "flags": flags,
                        "kernels_loaded": kernels_used,
                    }
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"test-backend-ops failed ({qtype} M={m_tok} trial={trial_idx}): rc={proc.returncode}\n"
                        f"{proc.stderr[-500:]}"
                    )

                for sh in shape_list:
                    case_name = f"{qtype.lower()}_{sh['name']}_m{m_tok}"
                    row = parsed.get(case_name)
                    if not row:
                        continue
                    k = int(sh["k"])
                    n = int(sh["n"])
                    us = float(row["us_per_run"])
                    flops = 2.0 * m_tok * n * k
                    w_bytes = k * n * GGML_BYTES_PER_WEIGHT[qtype]
                    x_bytes = m_tok * k * 4.0  # F32 activations
                    y_bytes = m_tok * n * 4.0  # F32 output
                    m_min = w_bytes + x_bytes + y_bytes
                    tflops = (flops / (us * 1e-6)) / 1e12 if us > 0 else 0.0
                    si_gbs = (m_min / (us * 1e-6)) / 1e9 if us > 0 else 0.0
                    rec = {
                        "trial": trial_idx,
                        "runs": row["runs"],
                        "us_per_run": us,
                        "tflops": tflops,
                        "si_gbs": si_gbs,
                        "reported_gib_s": row["reported_gib_s"],
                        "kb_per_run": row["kb_per_run"],
                        "flags": flags,
                    }
                    if flags["flagged"]:
                        per_shape_flagged[sh["name"]].append(rec)
                    else:
                        per_shape_trials[sh["name"]].append(rec)

                flag_str = f" FLAGGED({','.join(flags['reasons'])})" if flags["flagged"] else " clean"
                print(
                    f"  [llama test-backend-ops {qtype} M={m_tok} trial {trial_idx+1}/{trials}] "
                    f"parsed={len(parsed)}/{len(shape_list)}{flag_str}",
                    flush=True,
                )

            # Summarize each shape (clean trials primary; fall back to all trials if 0 clean, while reporting both)
            shapes_summary: dict[str, Any] = {}
            weighted_total_us = 0.0
            weighted_total_flops = 0.0
            weighted_total_bytes = 0.0
            for sh in shape_list:
                sname = sh["name"]
                k = int(sh["k"])
                n = int(sh["n"])
                ops_cnt = int(sh["ops_per_model"])
                clean_recs = per_shape_trials[sname]
                flagged_recs = per_shape_flagged[sname]
                all_recs = clean_recs + flagged_recs
                active = clean_recs if clean_recs else all_recs

                us_stats = summarize_series([r["us_per_run"] for r in active])
                tf_stats = summarize_series([r["tflops"] for r in active])
                gb_stats = summarize_series([r["si_gbs"] for r in active])

                flops = 2.0 * m_tok * n * k
                m_min = k * n * GGML_BYTES_PER_WEIGHT[qtype] + m_tok * (k + n) * 4.0
                med_us = float(us_stats["median"])
                roof = compute_roofline(m_min, flops, med_us * 1e-6)

                weighted_total_us += med_us * ops_cnt
                weighted_total_flops += flops * ops_cnt
                weighted_total_bytes += m_min * ops_cnt

                shapes_summary[sname] = {
                    "k": k,
                    "n": n,
                    "m": m_tok,
                    "ops_per_model": ops_cnt,
                    "role": sh["role"],
                    "used_clean_only": bool(clean_recs),
                    "n_clean": len(clean_recs),
                    "n_flagged": len(flagged_recs),
                    "us_per_op": us_stats,
                    "tflops": tf_stats,
                    "si_gbs": gb_stats,
                    "roofline_at_median": roof,
                    "clean_trials": clean_recs,
                    "flagged_trials": flagged_recs,
                }

            results_by_quant[qtype][f"m{m_tok}"] = {
                "m_tokens": m_tok,
                "quant_type": qtype,
                "shapes": shapes_summary,
                "weighted_32L_summary": {
                    "total_ms": weighted_total_us / 1000.0,
                    "total_us": weighted_total_us,
                    "effective_tflops": (weighted_total_flops / (weighted_total_us * 1e-6)) / 1e12 if weighted_total_us > 0 else 0.0,
                    "effective_mfu_pct": (((weighted_total_flops / (weighted_total_us * 1e-6)) / 1e12) / M1_PRO_SPECS["f_peak_tflops_fp16"]) * 100.0 if weighted_total_us > 0 else 0.0,
                    "effective_gbs": (weighted_total_bytes / (weighted_total_us * 1e-6)) / 1e9 if weighted_total_us > 0 else 0.0,
                },
            }
            if partial_out is not None:
                partial_out.parent.mkdir(parents=True, exist_ok=True)
                partial_out.write_text(
                    json.dumps(
                        {
                            "status": "partial",
                            "llama_backend_ops": results_by_quant,
                            "trial_logs": trial_logs,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )

    overall_after = capture_system_telemetry(_REPO_ROOT)
    return {
        "binary": str(TEST_BACKEND_OPS_BIN),
        "backend": "MTL0",
        "quant_types": list(quant_types),
        "token_counts": list(token_counts),
        "trials_per_config": trials,
        "results": results_by_quant,
        "trial_logs": trial_logs,
        "telemetry_summary": summarize_telemetry_delta(overall_before, overall_after),
    }


def run_mlx_matched_qmm_perf(
    token_counts: list[int] = (1024, 8192),
    bits: int = 4,
    group_size: int = 64,
    warmup: int = 3,
    repeats: int = 7,
    shapes: list[dict[str, Any]] | None = None,
    partial_out: Path | None = None,
    settle_thermal: bool = True,
) -> dict[str, Any]:
    """Benchmark MLX mx.quantized_matmul (4-bit affine g=64, bf16 activations) at matched Qwen3.5-9B shapes."""
    import_hygiene = ensure_clean_site_packages_import(_REPO_ROOT)
    import mlx.core as mx  # noqa: E402

    shape_list = shapes or QWEN35_9B_PROJECTION_SHAPES
    overall_before = capture_system_telemetry(_REPO_ROOT)
    results_by_m: dict[str, Any] = {}

    for m_tok in token_counts:
        shapes_summary: dict[str, Any] = {}
        weighted_total_us = 0.0
        weighted_total_flops = 0.0
        weighted_total_bytes = 0.0

        for sh in shape_list:
            sname = sh["name"]
            k = int(sh["k"])
            n = int(sh["n"])
            ops_cnt = int(sh["ops_per_model"])

            if settle_thermal:
                wait_for_thermal_nominal(max_wait_s=45.0, poll_s=5.0, repo_root=_REPO_ROOT)

            mx.clear_cache()
            # Match mlx-lm nn.QuantizedLinear: bf16 weights quantized with bits=4, group_size=64, affine
            w_fp = mx.random.normal((n, k)).astype(mx.bfloat16) * (1.0 / (k**0.5))
            w_q, scales, biases = mx.quantize(w_fp, group_size=group_size, bits=bits, mode="affine")
            x = mx.random.normal((1, m_tok, k)).astype(mx.bfloat16)
            mx.eval(w_q, scales, biases, x)
            del w_fp
            mx.clear_cache()

            w_bytes = float(w_q.nbytes + scales.nbytes + biases.nbytes)
            x_bytes = float(x.nbytes)
            y_bytes = float(m_tok * n * 2)  # bfloat16 output
            m_min = w_bytes + x_bytes + y_bytes
            flops = 2.0 * m_tok * n * k

            def _op() -> mx.array:
                return mx.quantized_matmul(
                    x,
                    w_q,
                    scales=scales,
                    biases=biases,
                    transpose=True,
                    group_size=group_size,
                    bits=bits,
                    mode="affine",
                )

            # Warmup
            for _ in range(warmup):
                out = _op()
                mx.eval(out)
            mx.synchronize()

            # Calibrate inner batch so very tiny ops (e.g. N=32) have >= 15 ms per timed sync
            t_p0 = time.perf_counter()
            out = _op()
            mx.eval(out)
            mx.synchronize()
            probe_ms = max((time.perf_counter() - t_p0) * 1000.0, 0.05)
            inner = min(32, max(1, int(15.0 / probe_ms))) if probe_ms < 5.0 else 1

            clean_recs: list[dict[str, Any]] = []
            flagged_recs: list[dict[str, Any]] = []

            for rep_i in range(repeats):
                rep_before = capture_system_telemetry(_REPO_ROOT)
                mx.synchronize()
                t0 = time.perf_counter()
                if inner == 1:
                    out = _op()
                    mx.eval(out)
                else:
                    outs = [_op() for _ in range(inner)]
                    mx.eval(outs)
                mx.synchronize()
                dt_s = (time.perf_counter() - t0) / inner
                rep_after = capture_system_telemetry(_REPO_ROOT)
                delta = summarize_telemetry_delta(rep_before, rep_after)
                flags = evaluate_run_flags(delta)

                us = dt_s * 1e6
                tflops = (flops / dt_s) / 1e12 if dt_s > 0 else 0.0
                si_gbs = (m_min / dt_s) / 1e9 if dt_s > 0 else 0.0
                rec = {
                    "trial": rep_i,
                    "inner_batch": inner,
                    "us_per_run": us,
                    "tflops": tflops,
                    "si_gbs": si_gbs,
                    "telemetry_summary": delta,
                    "flags": flags,
                }
                if flags["flagged"]:
                    flagged_recs.append(rec)
                else:
                    clean_recs.append(rec)

            active = clean_recs if clean_recs else (clean_recs + flagged_recs)
            us_stats = summarize_series([r["us_per_run"] for r in active])
            tf_stats = summarize_series([r["tflops"] for r in active])
            gb_stats = summarize_series([r["si_gbs"] for r in active])
            med_us = float(us_stats["median"])
            roof = compute_roofline(m_min, flops, med_us * 1e-6)

            weighted_total_us += med_us * ops_cnt
            weighted_total_flops += flops * ops_cnt
            weighted_total_bytes += m_min * ops_cnt

            shapes_summary[sname] = {
                "k": k,
                "n": n,
                "m": m_tok,
                "ops_per_model": ops_cnt,
                "role": sh["role"],
                "inner_batch": inner,
                "w_bytes": int(w_bytes),
                "used_clean_only": bool(clean_recs),
                "n_clean": len(clean_recs),
                "n_flagged": len(flagged_recs),
                "us_per_op": us_stats,
                "tflops": tf_stats,
                "si_gbs": gb_stats,
                "roofline_at_median": roof,
                "clean_trials": clean_recs,
                "flagged_trials": flagged_recs,
            }
            print(
                f"  [mlx qmm M={m_tok:4d} {sname:15s} ({k}->{n})] "
                f"med={med_us:9.1f} us | {tf_stats['median']:.3f} TFLOP/s "
                f"| MFU={roof['mfu_pct']:.1f}% | clean={len(clean_recs)}/{repeats}",
                flush=True,
            )

            del w_q, scales, biases, x, out
            mx.clear_cache()

        results_by_m[f"m{m_tok}"] = {
            "m_tokens": m_tok,
            "bits": bits,
            "group_size": group_size,
            "mode": "affine",
            "activation_dtype": "bfloat16",
            "shapes": shapes_summary,
            "weighted_32L_summary": {
                "total_ms": weighted_total_us / 1000.0,
                "total_us": weighted_total_us,
                "effective_tflops": (weighted_total_flops / (weighted_total_us * 1e-6)) / 1e12 if weighted_total_us > 0 else 0.0,
                "effective_mfu_pct": (((weighted_total_flops / (weighted_total_us * 1e-6)) / 1e12) / M1_PRO_SPECS["f_peak_tflops_fp16"]) * 100.0 if weighted_total_us > 0 else 0.0,
                "effective_gbs": (weighted_total_bytes / (weighted_total_us * 1e-6)) / 1e9 if weighted_total_us > 0 else 0.0,
            },
        }
        if partial_out is not None:
            partial_out.parent.mkdir(parents=True, exist_ok=True)
            partial_out.write_text(
                json.dumps({"status": "partial", "mlx_qmm": results_by_m}, indent=2) + "\n",
                encoding="utf-8",
            )

    overall_after = capture_system_telemetry(_REPO_ROOT)
    return {
        "runtime": "mlx_quantized_matmul",
        "mlx_device": str(mx.default_device()),
        "import_hygiene": import_hygiene,
        "bits": bits,
        "group_size": group_size,
        "mode": "affine",
        "activation_dtype": "bfloat16",
        "token_counts": list(token_counts),
        "repeats_per_shape": repeats,
        "results": results_by_m,
        "telemetry_summary": summarize_telemetry_delta(overall_before, overall_after),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run matched per-op llama.cpp Metal vs MLX QMM benchmarks")
    parser.add_argument("--mode", choices=["both", "llama", "mlx"], default="both")
    parser.add_argument("--llama-trials", type=int, default=5)
    parser.add_argument("--mlx-repeats", type=int, default=7)
    parser.add_argument("--out", type=Path, default=_REPO_ROOT / "tmp" / "ops_matched.json")
    args = parser.parse_args()

    payload: dict[str, Any] = {
        "hardware_specs": M1_PRO_SPECS,
        "gpu_freq_gating_note": "GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).",
        "shapes": QWEN35_9B_PROJECTION_SHAPES,
    }
    if args.mode in ("both", "llama"):
        payload["llama_backend_ops"] = run_llama_backend_ops_perf(
            trials=args.llama_trials,
            partial_out=_REPO_ROOT / "tmp" / "ops_matched_llama_partial.json",
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.mode in ("both", "mlx"):
        payload["mlx_qmm"] = run_mlx_matched_qmm_perf(
            repeats=args.mlx_repeats,
            partial_out=_REPO_ROOT / "tmp" / "ops_matched_mlx_partial.json",
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
