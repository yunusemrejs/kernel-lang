"""Task 2: Interleaved ABBA per-op re-profile at M=1024 (llama.cpp Metal MUL_MAT vs MLX quantized_matmul).

Eliminates the M=1024 drift observed in the original sequential single-dispatch MLX run by:
  1. Pre-allocating all 6 Qwen3.5-9B projection shapes (~120 MB total) to avoid per-shape allocator churn.
  2. Running true cross-runtime ABBA cycles: [Q4_0, MLX, MLX, Q4_0] (+ interleaved Q4_K).
  3. Alternating shape traversal order (forward/reverse) across MLX trials.
  4. Warming up the GPU (>=100 ms steady-state compute) immediately before each timed batch with
     zero subprocess telemetry pauses between warmup and measurement.
  5. Recording memory_pressure -Q, sysctl vm.swapusage, and ProcessInfo.thermalState before/after.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from harness.stats import summarize_series  # noqa: E402
from model.profile_ops_matched import (  # noqa: E402
    GGML_BYTES_PER_WEIGHT,
    TEST_BACKEND_OPS_BIN,
    _parse_test_backend_ops_stdout,
    _write_ops_test_file,
)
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

# Inner batch counts targeting ~150-250 ms continuous GPU execution per timed window at M=1024
M1024_INNER_BATCH: dict[str, int] = {
    "ffn_gate_up": 6,      # ~220 ms
    "ffn_down": 6,         # ~220 ms
    "qkv_and_q_proj": 8,   # ~192 ms
    "hidden_square": 16,   # ~193 ms
    "full_attn_kv": 48,    # ~148 ms
    "linear_attn_ab": 256, # ~45 ms
}

M1024_WARMUP_BATCH: dict[str, int] = {
    "ffn_gate_up": 4,
    "ffn_down": 4,
    "qkv_and_q_proj": 6,
    "hidden_square": 10,
    "full_attn_kv": 24,
    "linear_attn_ab": 128,
}


def _run_llama_once(qtype: str, m_tok: int, test_file: Path, shapes: list[dict[str, Any]], trial_idx: int) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    before = capture_system_telemetry(_REPO_ROOT)
    proc = subprocess.run(
        [str(TEST_BACKEND_OPS_BIN), "perf", "-b", "MTL0", "--test-file", str(test_file)],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    after = capture_system_telemetry(_REPO_ROOT)
    delta = summarize_telemetry_delta(before, after)
    flags = evaluate_run_flags(delta)
    if proc.returncode != 0:
        raise RuntimeError(f"test-backend-ops {qtype} failed rc={proc.returncode}: {proc.stderr[-400:]}")
    parsed = _parse_test_backend_ops_stdout(proc.stdout)

    per_shape: dict[str, dict[str, Any]] = {}
    for sh in shapes:
        sname = sh["name"]
        case_name = f"{qtype.lower()}_{sname}_m{m_tok}"
        row = parsed[case_name]
        k, n = int(sh["k"]), int(sh["n"])
        us = float(row["us_per_run"])
        flops = 2.0 * m_tok * n * k
        m_min = k * n * GGML_BYTES_PER_WEIGHT[qtype] + m_tok * (k + n) * 4.0
        per_shape[sname] = {
            "trial": trial_idx,
            "runs": row["runs"],
            "us_per_run": us,
            "tflops": (flops / (us * 1e-6)) / 1e12,
            "si_gbs": (m_min / (us * 1e-6)) / 1e9,
            "reported_gib_s": row["reported_gib_s"],
            "kb_per_run": row["kb_per_run"],
            "flags": flags,
        }
    log_entry = {
        "runtime": f"llama_{qtype}",
        "trial": trial_idx,
        "parsed_count": len(parsed),
        "telemetry_summary": delta,
        "flags": flags,
    }
    return per_shape, log_entry


def _prepare_mlx_tensors(shapes: list[dict[str, Any]], m_tok: int, bits: int = 4, group_size: int = 64) -> dict[str, dict[str, Any]]:
    import mlx.core as mx

    mx.random.seed(42)
    prepared: dict[str, dict[str, Any]] = {}
    for sh in shapes:
        sname = sh["name"]
        k, n = int(sh["k"]), int(sh["n"])
        w_fp = mx.random.normal((n, k)).astype(mx.bfloat16) * (1.0 / (k**0.5))
        w_q, scales, biases = mx.quantize(w_fp, group_size=group_size, bits=bits, mode="affine")
        x = mx.random.normal((1, m_tok, k)).astype(mx.bfloat16)
        mx.eval(w_q, scales, biases, x)
        del w_fp
        w_bytes = float(w_q.nbytes + scales.nbytes + biases.nbytes)
        x_bytes = float(x.nbytes)
        y_bytes = float(m_tok * n * 2)
        prepared[sname] = {
            "k": k,
            "n": n,
            "ops_per_model": int(sh["ops_per_model"]),
            "role": sh["role"],
            "w_q": w_q,
            "scales": scales,
            "biases": biases,
            "x": x,
            "w_bytes": w_bytes,
            "m_min": w_bytes + x_bytes + y_bytes,
            "flops": 2.0 * m_tok * n * k,
        }
    mx.clear_cache()
    return prepared


def _run_mlx_trial(
    prepared: dict[str, dict[str, Any]],
    shapes: list[dict[str, Any]],
    trial_idx: int,
    *,
    reverse_order: bool,
    bits: int = 4,
    group_size: int = 64,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    import mlx.core as mx

    order = list(reversed(shapes)) if reverse_order else list(shapes)
    before = capture_system_telemetry(_REPO_ROOT)

    # Global GPU wake-up before the timed sweep so GPU P-state is already active
    wake_d = prepared["hidden_square"]
    for _ in range(4):
        w_out = mx.quantized_matmul(
            wake_d["x"], wake_d["w_q"], scales=wake_d["scales"], biases=wake_d["biases"],
            transpose=True, group_size=group_size, bits=bits, mode="affine",
        )
        mx.eval(w_out)
    mx.synchronize()

    per_shape_raw: dict[str, tuple[float, int]] = {}
    for sh in order:
        sname = sh["name"]
        d = prepared[sname]
        warmup_n = M1024_WARMUP_BATCH[sname]
        inner_n = M1024_INNER_BATCH[sname]

        def _op() -> mx.array:
            return mx.quantized_matmul(
                d["x"], d["w_q"], scales=d["scales"], biases=d["biases"],
                transpose=True, group_size=group_size, bits=bits, mode="affine",
            )

        # Per-shape steady-state warmup directly preceding timed batch (no subprocesses in between)
        w_outs = [_op() for _ in range(warmup_n)]
        mx.eval(*w_outs)
        mx.synchronize()

        t0 = time.perf_counter()
        outs = [_op() for _ in range(inner_n)]
        mx.eval(*outs)
        mx.synchronize()
        dt_s = (time.perf_counter() - t0) / inner_n
        per_shape_raw[sname] = (dt_s, inner_n)

    after = capture_system_telemetry(_REPO_ROOT)
    delta = summarize_telemetry_delta(before, after)
    flags = evaluate_run_flags(delta)

    per_shape: dict[str, dict[str, Any]] = {}
    for sh in shapes:
        sname = sh["name"]
        d = prepared[sname]
        dt_s, inner_n = per_shape_raw[sname]
        us = dt_s * 1e6
        per_shape[sname] = {
            "trial": trial_idx,
            "inner_batch": inner_n,
            "shape_order": "reverse" if reverse_order else "forward",
            "us_per_run": us,
            "tflops": (d["flops"] / dt_s) / 1e12,
            "si_gbs": (d["m_min"] / dt_s) / 1e9,
            "flags": flags,
        }
    log_entry = {
        "runtime": "mlx_4bit_g64",
        "trial": trial_idx,
        "shape_order": "reverse" if reverse_order else "forward",
        "telemetry_summary": delta,
        "flags": flags,
    }
    return per_shape, log_entry


def _summarize_runtime(
    records_by_shape: dict[str, list[dict[str, Any]]],
    shapes: list[dict[str, Any]],
    m_tok: int,
    *,
    is_mlx: bool,
    qtype: str | None = None,
    prepared: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    shapes_summary: dict[str, Any] = {}
    weighted_total_us = 0.0
    weighted_total_flops = 0.0
    weighted_total_bytes = 0.0

    for sh in shapes:
        sname = sh["name"]
        k, n, ops_cnt = int(sh["k"]), int(sh["n"]), int(sh["ops_per_model"])
        recs = records_by_shape[sname]
        clean = [r for r in recs if not r["flags"]["flagged"]]
        flagged = [r for r in recs if r["flags"]["flagged"]]
        active = clean if clean else recs

        us_vals = [float(r["us_per_run"]) for r in active]
        us_stats = summarize_series(us_vals)
        tf_stats = summarize_series([float(r["tflops"]) for r in active])
        gb_stats = summarize_series([float(r["si_gbs"]) for r in active])
        med_us = float(us_stats["median"])

        flops = 2.0 * m_tok * n * k
        if is_mlx:
            assert prepared is not None
            m_min = float(prepared[sname]["m_min"])
        else:
            assert qtype is not None
            m_min = k * n * GGML_BYTES_PER_WEIGHT[qtype] + m_tok * (k + n) * 4.0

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
            "used_clean_only": bool(clean),
            "n_clean": len(clean),
            "n_flagged": len(flagged),
            "trial_us": us_vals,
            "min_us": min(us_vals),
            "max_us": max(us_vals),
            "spread_us": max(us_vals) - min(us_vals),
            "us_per_op": us_stats,
            "tflops": tf_stats,
            "si_gbs": gb_stats,
            "roofline_at_median": roof,
            "clean_trials": clean,
            "flagged_trials": flagged,
        }

    return {
        "m_tokens": m_tok,
        "shapes": shapes_summary,
        "weighted_32L_summary": {
            "total_ms": weighted_total_us / 1000.0,
            "total_us": weighted_total_us,
            "effective_tflops": (weighted_total_flops / (weighted_total_us * 1e-6)) / 1e12,
            "effective_mfu_pct": (((weighted_total_flops / (weighted_total_us * 1e-6)) / 1e12) / M1_PRO_SPECS["f_peak_tflops_fp16"]) * 100.0,
            "effective_gbs": (weighted_total_bytes / (weighted_total_us * 1e-6)) / 1e9,
        },
    }


def run_abba_m1024(abba_cycles: int = 3, include_q4_k: bool = True, out_path: Path | None = None) -> dict[str, Any]:
    import_hygiene = ensure_clean_site_packages_import(_REPO_ROOT)
    import mlx.core as mx

    m_tok = 1024
    shapes = QWEN35_9B_PROJECTION_SHAPES
    q40_file = _REPO_ROOT / "tmp" / "ops_q4_0_m1024.txt"
    q4k_file = _REPO_ROOT / "tmp" / "ops_q4_k_m1024.txt"
    _write_ops_test_file(q40_file, "Q4_0", m_tok, shapes)
    if include_q4_k:
        _write_ops_test_file(q4k_file, "Q4_K", m_tok, shapes)

    wait_for_thermal_nominal(max_wait_s=45.0, poll_s=5.0, repo_root=_REPO_ROOT)
    overall_before = capture_system_telemetry(_REPO_ROOT)
    prepared = _prepare_mlx_tensors(shapes, m_tok)

    mlx_recs: dict[str, list[dict[str, Any]]] = {sh["name"]: [] for sh in shapes}
    q40_recs: dict[str, list[dict[str, Any]]] = {sh["name"]: [] for sh in shapes}
    q4k_recs: dict[str, list[dict[str, Any]]] = {sh["name"]: [] for sh in shapes}
    schedule_log: list[dict[str, Any]] = []

    mlx_idx = 0
    q40_idx = 0
    q4k_idx = 0

    for cyc in range(abba_cycles):
        # True ABBA cross-runtime sequence: A (Q4_0), B (MLX fwd), B (MLX rev), A (Q4_0), plus interleaved Q4_K
        print(f"=== ABBA Cycle {cyc+1}/{abba_cycles} ===", flush=True)
        for slot in ("Q4_0", "MLX_FWD", "MLX_REV", "Q4_0"):
            wait_for_thermal_nominal(max_wait_s=30.0, poll_s=5.0, repo_root=_REPO_ROOT)
            if slot == "Q4_0":
                ps, log_e = _run_llama_once("Q4_0", m_tok, q40_file, shapes, q40_idx)
                for sn, rec in ps.items():
                    q40_recs[sn].append(rec)
                schedule_log.append({"cycle": cyc + 1, "slot": slot, **log_e})
                print(
                    f"  [C{cyc+1} Q4_0 #{q40_idx}] hidden_sq={ps['hidden_square']['us_per_run']:.1f} us "
                    f"gate_up={ps['ffn_gate_up']['us_per_run']:.1f} us flagged={log_e['flags']['flagged']}",
                    flush=True,
                )
                q40_idx += 1
            else:
                rev = slot == "MLX_REV"
                ps, log_e = _run_mlx_trial(prepared, shapes, mlx_idx, reverse_order=rev)
                for sn, rec in ps.items():
                    mlx_recs[sn].append(rec)
                schedule_log.append({"cycle": cyc + 1, "slot": slot, **log_e})
                print(
                    f"  [C{cyc+1} {slot} #{mlx_idx}] hidden_sq={ps['hidden_square']['us_per_run']:.1f} us "
                    f"gate_up={ps['ffn_gate_up']['us_per_run']:.1f} us flagged={log_e['flags']['flagged']}",
                    flush=True,
                )
                mlx_idx += 1

        if include_q4_k:
            wait_for_thermal_nominal(max_wait_s=30.0, poll_s=5.0, repo_root=_REPO_ROOT)
            ps, log_e = _run_llama_once("Q4_K", m_tok, q4k_file, shapes, q4k_idx)
            for sn, rec in ps.items():
                q4k_recs[sn].append(rec)
            schedule_log.append({"cycle": cyc + 1, "slot": "Q4_K", **log_e})
            print(
                f"  [C{cyc+1} Q4_K #{q4k_idx}] hidden_sq={ps['hidden_square']['us_per_run']:.1f} us "
                f"gate_up={ps['ffn_gate_up']['us_per_run']:.1f} us flagged={log_e['flags']['flagged']}",
                flush=True,
            )
            q4k_idx += 1

    overall_after = capture_system_telemetry(_REPO_ROOT)
    overall_delta = summarize_telemetry_delta(overall_before, overall_after)

    payload: dict[str, Any] = {
        "methodology": (
            f"True cross-runtime ABBA interleaving ({abba_cycles} cycles of [llama.cpp Q4_0, MLX forward, MLX reverse, llama.cpp Q4_0]"
            + (", interleaved with 1 llama.cpp Q4_K per cycle" if include_q4_k else "")
            + "). MLX pre-allocates all 6 shapes (~120 MB) and runs steady-state GPU warmup + batched inner dispatches "
            "per shape with zero subprocess telemetry pauses between warmup and measurement."
        ),
        "thermal_gating_disclosure": "Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no sudo).",
        "mlx_device": str(mx.default_device()),
        "import_hygiene": import_hygiene,
        "abba_cycles": abba_cycles,
        "inner_batch_by_shape": M1024_INNER_BATCH,
        "warmup_batch_by_shape": M1024_WARMUP_BATCH,
        "telemetry_before": overall_before,
        "telemetry_after": overall_after,
        "telemetry_summary": overall_delta,
        "swap_growth_flagged": float(overall_delta["swap_delta_mb"]) > 64.0,
        "mlx_qmm_m1024": _summarize_runtime(mlx_recs, shapes, m_tok, is_mlx=True, prepared=prepared),
        "llama_q4_0_m1024": _summarize_runtime(q40_recs, shapes, m_tok, is_mlx=False, qtype="Q4_0"),
        "llama_q4_k_m1024": _summarize_runtime(q4k_recs, shapes, m_tok, is_mlx=False, qtype="Q4_K") if include_q4_k else None,
        "schedule_log": schedule_log,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_path}", flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run cross-runtime ABBA per-op re-profile at M=1024")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--no-q4-k", action="store_true")
    parser.add_argument("--out", type=Path, default=_REPO_ROOT / "tmp" / "reprofile_ops_m1024_abba.json")
    args = parser.parse_args()
    run_abba_m1024(abba_cycles=args.cycles, include_q4_k=not args.no_q4_k, out_path=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
