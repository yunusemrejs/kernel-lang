"""STEP A lower-swap re-profile orchestrator for Qwen3.5-9B on Apple M1 Pro.

Runs one model at a time in isolated subprocesses, alternates across runtimes to
control drift, records per-run telemetry/flags (swap > 64 MB or thermal != nominal),
retries flagged runs once after settling, and persists partial JSON after every stage.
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
from model.profile_llamacpp import (  # noqa: E402
    LLAMA_BENCH_BIN,
    LLAMA_COMPLETION_BIN,
    _gguf_tensor_stats,
    run_single_llama_regime,
)
from model.profile_mlxlm import _inspect_safetensors_dir  # noqa: E402
from model.profile_ops_matched import (  # noqa: E402
    run_llama_backend_ops_perf,
    run_mlx_matched_qmm_perf,
)
from model.reprofile_report import build_reprofile_summary_and_md  # noqa: E402
from model.telemetry import (  # noqa: E402
    M1_PRO_SPECS,
    SWAP_FLAG_THRESHOLD_MB,
    capture_system_telemetry,
    evaluate_run_flags,
    summarize_telemetry_delta,
    wait_for_thermal_nominal,
)

Q4_0_GGUF = _REPO_ROOT / "models" / "qwen3.5-9b-gguf" / "Qwen3.5-9B-Q4_0.gguf"
Q4_KM_GGUF = _REPO_ROOT / "models" / "qwen3.5-9b-gguf" / "Qwen3.5-9B-Q4_K_M.gguf"
MLX_DIR = _REPO_ROOT / "models" / "qwen3.5-9b-mlx-4bit"
VENV_PY = _REPO_ROOT / ".venv" / "bin" / "python"
OUT_JSON = _REPO_ROOT / "results" / "m0" / "reprofile.json"
OUT_MD = _REPO_ROOT / "results" / "m0" / "reprofile.md"


def _save_state(state: dict[str, Any], out_json: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def _compute_gguf_format_info(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing GGUF model ({label}): {path}")
    fsize = path.stat().st_size
    stats = _gguf_tensor_stats(path)
    meta = stats["metadata"]
    arch = str(meta.get("general.architecture", "qwen35"))
    n_layers = int(meta.get(f"{arch}.block_count", 32))
    n_params = int(stats["total_params"])
    t_bytes = int(stats["tensor_data_bytes"])
    bpw_tensor = (t_bytes * 8.0 / n_params) if n_params > 0 else 0.0
    bpw_file = (fsize * 8.0 / n_params) if n_params > 0 else 0.0
    return {
        "label": label,
        "path": str(path),
        "architecture": arch,
        "n_layers": n_layers,
        "tensor_count": int(stats["tensor_count"]),
        "n_params": n_params,
        "file_size_bytes": fsize,
        "file_size_gb": fsize / 1e9,
        "file_size_gib": fsize / (1024**3),
        "tensor_data_bytes": t_bytes,
        "tensor_data_gb": t_bytes / 1e9,
        "tensor_data_gib": t_bytes / (1024**3),
        "bpw_tensor": bpw_tensor,
        "bpw_file": bpw_file,
    }


def collect_format_match() -> dict[str, Any]:
    cfg = json.loads((MLX_DIR / "config.json").read_text(encoding="utf-8"))
    quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
    bits = int(quant.get("bits", 4))
    gs = int(quant.get("group_size", 64))
    mlx_st = _inspect_safetensors_dir(MLX_DIR, bits=bits, group_size=gs)

    q4_0 = _compute_gguf_format_info(Q4_0_GGUF, "llama.cpp_q4_0")
    q4_km = _compute_gguf_format_info(Q4_KM_GGUF, "llama.cpp_q4_k_m")
    mlx_bpw = float(mlx_st["effective_bpw_text"])
    q4_0_diff = q4_0["bpw_tensor"] - mlx_bpw
    q4_km_diff = q4_km["bpw_tensor"] - mlx_bpw
    return {
        "llama_q4_0": q4_0,
        "llama_q4_k_m": q4_km,
        "mlx_4bit_g64": {
            "label": "mlx_lm_4bit_g64",
            "path": str(MLX_DIR),
            "bits": bits,
            "group_size": gs,
            "mode": quant.get("mode", "affine"),
            "n_layers": int(cfg.get("text_config", cfg).get("num_hidden_layers", 32)),
            **mlx_st,
        },
        "comparison": {
            "q4_0_minus_mlx_bpw": q4_0_diff,
            "q4_0_within_0_3_bpw_of_mlx": abs(q4_0_diff) <= 0.3,
            "q4_k_m_minus_mlx_bpw": q4_km_diff,
            "q4_k_m_within_0_3_bpw_of_mlx": abs(q4_km_diff) <= 0.3,
        },
    }


def _extract_llama_rows(res: dict[str, Any]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for row in res.get("results") or []:
        np_v = int(row.get("n_prompt", 0))
        ng_v = int(row.get("n_gen", 0))
        nd_v = int(row.get("n_depth", 0))
        samples = [float(x) for x in (row.get("samples_ts") or [])]
        if not samples and "avg_ts" in row:
            samples = [float(row["avg_ts"])]
        if np_v == 1024 and ng_v == 0 and nd_v == 0:
            out["prefill_1k"] = samples
        elif np_v == 8192 and ng_v == 0 and nd_v == 0:
            out["prefill_8k"] = samples
        elif np_v == 0 and ng_v == 128 and nd_v == 0:
            out["decode_0"] = samples
        elif np_v == 0 and ng_v == 128 and nd_v == 1024:
            out["decode_1k"] = samples
        elif np_v == 0 and ng_v == 128 and nd_v == 8192:
            out["decode_8k"] = samples
    return out


def _run_llama_step_with_retry(
    runtime_key: str,
    gguf_path: Path,
    regime: str,
    repetitions: int,
    round_idx: int,
    run_log: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run one llama-bench step; if flagged, settle and retry ONCE."""
    records: list[dict[str, Any]] = []
    for attempt in (0, 1):
        settle = wait_for_thermal_nominal(max_wait_s=60.0, poll_s=5.0, repo_root=_REPO_ROOT)
        if attempt == 1:
            time.sleep(10.0)
            settle = wait_for_thermal_nominal(max_wait_s=60.0, poll_s=5.0, repo_root=_REPO_ROOT)
        res = run_single_llama_regime(
            gguf_path=gguf_path,
            regime=regime,
            repetitions=repetitions,
            prefer_fa=True,
            use_probe_warmup_for_8k=True,
        )
        extracted = _extract_llama_rows(res)
        flags = res["flags"]
        rec = {
            "runtime": runtime_key,
            "regime_cmd": regime,
            "round": round_idx,
            "attempt": attempt,
            "is_retry": attempt == 1,
            "repetitions": repetitions,
            "returncode": res["returncode"],
            "flash_attn_used": res.get("flash_attn_used"),
            "extracted_samples_ts": extracted,
            "telemetry_summary": res["telemetry_summary"],
            "flags": flags,
            "settle_wait_s": settle["waited_s"],
        }
        records.append(rec)
        run_log.append(rec)
        tag = f"FLAGGED({','.join(flags['reasons'])})" if flags["flagged"] else "clean"
        summary_vals = ", ".join(f"{k}={v[0]:.2f}" if len(v) == 1 else f"{k}=[{len(v)}]" for k, v in extracted.items())
        print(
            f"  [R{round_idx} a{attempt} {runtime_key:14s} {regime:10s}] {summary_vals} | "
            f"swap_d={res['telemetry_summary']['swap_delta_mb']}MB "
            f"therm={res['telemetry_summary']['thermal_before']}->{res['telemetry_summary']['thermal_after']} [{tag}]",
            flush=True,
        )
        if not flags["flagged"]:
            break
    return records


def _run_mlx_step_with_retry(
    context_tag: str,
    round_idx: int,
    run_log: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run one isolated mlx-lm subprocess (1 repeat, prompt caching OFF); retry ONCE if flagged."""
    records: list[dict[str, Any]] = []
    for attempt in (0, 1):
        settle = wait_for_thermal_nominal(max_wait_s=60.0, poll_s=5.0, repo_root=_REPO_ROOT)
        if attempt == 1:
            time.sleep(10.0)
            settle = wait_for_thermal_nominal(max_wait_s=60.0, poll_s=5.0, repo_root=_REPO_ROOT)
        tmp_out = _REPO_ROOT / "tmp" / f"reprofile_mlx_{context_tag}_r{round_idx}_a{attempt}.json"
        before = capture_system_telemetry(_REPO_ROOT)
        cmd = [
            str(VENV_PY),
            str(_REPO_ROOT / "model" / "profile_mlxlm.py"),
            "--model-dir",
            str(MLX_DIR),
            "--contexts",
            context_tag,
            "--repeats",
            "1",
            "--out",
            str(tmp_out),
        ]
        proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=900, check=False)
        after = capture_system_telemetry(_REPO_ROOT)
        proc_delta = summarize_telemetry_delta(before, after)
        proc_flags = evaluate_run_flags(proc_delta)

        extracted: dict[str, list[float]] = {}
        inner_delta = proc_delta
        inner_flags = proc_flags
        peak_bytes = None
        if proc.returncode == 0 and tmp_out.exists():
            data = json.loads(tmp_out.read_text(encoding="utf-8"))
            ctx_obj = data.get("contexts", {}).get(f"ctx_{context_tag}", {})
            if ctx_obj:
                extracted[f"prefill_{context_tag}"] = [float(x) for x in ctx_obj["prefill"]["samples_ts"]]
                extracted[f"decode_{context_tag}"] = [float(x) for x in ctx_obj["decode"]["samples_ts"]]
                peak_bytes = ctx_obj.get("peak_memory_bytes")
                per_rep = ctx_obj.get("per_repeat", [])
                if per_rep:
                    inner_delta = per_rep[0]["telemetry_summary"]
                    inner_flags = per_rep[0]["flags"]

        # Flag if EITHER the full subprocess OR the inner timed repeat exceeded swap/thermal thresholds
        combined_reasons = list(dict.fromkeys(proc_flags["reasons"] + inner_flags["reasons"]))
        combined_flags = {
            "flagged": bool(proc_flags["flagged"] or inner_flags["flagged"]),
            "swap_flag": bool(proc_flags["swap_flag"] or inner_flags["swap_flag"]),
            "thermal_flag": bool(proc_flags["thermal_flag"] or inner_flags["thermal_flag"]),
            "swap_threshold_mb": SWAP_FLAG_THRESHOLD_MB,
            "reasons": combined_reasons,
        }
        rec = {
            "runtime": "mlx_lm_4bit",
            "regime_cmd": f"ctx_{context_tag}",
            "round": round_idx,
            "attempt": attempt,
            "is_retry": attempt == 1,
            "repetitions": 1,
            "returncode": proc.returncode,
            "extracted_samples_ts": extracted,
            "peak_memory_bytes": peak_bytes,
            "telemetry_summary": proc_delta,
            "inner_repeat_telemetry_summary": inner_delta,
            "flags": combined_flags,
            "settle_wait_s": settle["waited_s"],
        }
        if proc.returncode != 0:
            rec["stderr_tail"] = "\n".join(proc.stderr.splitlines()[-30:])
        records.append(rec)
        run_log.append(rec)
        tag = f"FLAGGED({','.join(combined_flags['reasons'])})" if combined_flags["flagged"] else "clean"
        summary_vals = ", ".join(f"{k}={v[0]:.2f}" for k, v in extracted.items() if v)
        print(
            f"  [R{round_idx} a{attempt} {'mlx_lm_4bit':14s} ctx_{context_tag:6s}] {summary_vals} | "
            f"swap_d={proc_delta['swap_delta_mb']}MB "
            f"therm={proc_delta['thermal_before']}->{proc_delta['thermal_after']} [{tag}]",
            flush=True,
        )
        if not combined_flags["flagged"]:
            break
    return records


def _run_ggml_sched_perf_probe(gguf_path: Path) -> dict[str, Any]:
    """Run llama-cli on Q4_0 with 1024-token prompt to capture GGML perf & sched summary lines."""
    prompt_text = " ".join(["metal"] * 1020)
    cmd = [
        str(LLAMA_COMPLETION_BIN),
        "-m",
        str(gguf_path),
        "-p",
        prompt_text,
        "-n",
        "1",
        "-ngl",
        "99",
        "-fa",
        "on",
        "--single-turn",
        "--simple-io",
        "--perf",
        "--no-display-prompt",
    ]
    before = capture_system_telemetry(_REPO_ROOT)
    proc = subprocess.run(
        cmd,
        cwd=str(_REPO_ROOT),
        input="",
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    after = capture_system_telemetry(_REPO_ROOT)
    combined_lines = proc.stderr.splitlines() + proc.stdout.splitlines()
    perf_lines = [
        ln
        for ln in combined_lines
        if any(
            tok in ln
            for tok in ("llama_perf", "prompt eval", "eval time", "ggml_metal", "ggml_backend_sched", "[ Prompt:")
        )
    ]
    return {
        "cmd_summary": f"llama-cli -m {gguf_path.name} -p <1020 tokens> -n 1 -ngl 99 -fa on --single-turn --simple-io --perf",
        "returncode": proc.returncode,
        "perf_lines": perf_lines[-40:],
        "telemetry_summary": summarize_telemetry_delta(before, after),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run STEP A lower-swap re-profile of Qwen3.5-9B")
    parser.add_argument("--rounds-1k", type=int, default=5)
    parser.add_argument("--rounds-8k", type=int, default=5)
    parser.add_argument("--llama-op-trials", type=int, default=5)
    parser.add_argument("--mlx-op-repeats", type=int, default=7)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=OUT_MD)
    parser.add_argument("--resume", action="store_true", help="Resume from existing reprofile.json")
    parser.add_argument(
        "--stage",
        choices=["all", "formats", "e2e_1k", "e2e_8k", "ops_llama", "ops_mlx", "report"],
        default="all",
    )
    args = parser.parse_args()

    if args.resume and args.out_json.exists():
        state: dict[str, Any] = json.loads(args.out_json.read_text(encoding="utf-8"))
    else:
        state = {
            "phase": "M0_STEP_A_LOWER_SWAP_REPROFILE",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hardware_specs": M1_PRO_SPECS,
            "thermal_gating_disclosure": (
                "Thermal gating: ProcessInfo.thermalState only; "
                "GPU-frequency gating via powermetrics is unavailable (no sudo)."
            ),
            "swap_flag_threshold_mb": SWAP_FLAG_THRESHOLD_MB,
            "llama_bench_bin": str(LLAMA_BENCH_BIN),
            "pre_measurement_telemetry": capture_system_telemetry(_REPO_ROOT),
            "run_log_1k": [],
            "run_log_8k": [],
        }

    # Stage 0: Format match
    if args.stage in ("all", "formats") or "formats" not in state:
        print("=== Stage 0: Format Match & BPW Verification ===", flush=True)
        state["formats"] = collect_format_match()
        state["pre_measurement_telemetry"] = state.get("pre_measurement_telemetry") or capture_system_telemetry(_REPO_ROOT)
        _save_state(state, args.out_json)
        fm = state["formats"]
        print(
            f"  Q4_0 bpw={fm['llama_q4_0']['bpw_tensor']:.4f} ({fm['llama_q4_0']['file_size_gb']:.4f} GB) | "
            f"Q4_K_M bpw={fm['llama_q4_k_m']['bpw_tensor']:.4f} ({fm['llama_q4_k_m']['file_size_gb']:.4f} GB) | "
            f"MLX 4bit g64 bpw={fm['mlx_4bit_g64']['effective_bpw_text']:.4f} ({fm['mlx_4bit_g64']['text_tensor_gb']:.4f} GB text)",
            flush=True,
        )

    # Stage 1A: Alternating 1k + d=0 end-to-end runs (5 rounds)
    if args.stage in ("all", "e2e_1k"):
        print(f"=== Stage 1A: Alternating 1k + d=0 Re-Profile ({args.rounds_1k} rounds) ===", flush=True)
        done_rounds = {r["round"] for r in state.get("run_log_1k", []) if r.get("runtime") == "llama_q4_k_m" and r.get("regime_cmd") == "decode_1k"}
        for r_idx in range(1, args.rounds_1k + 1):
            if args.resume and r_idx in done_rounds:
                continue
            print(f"--- 1k Round {r_idx}/{args.rounds_1k} (Q4_0 -> MLX -> Q4_K_M) ---", flush=True)
            _run_llama_step_with_retry("llama_q4_0", Q4_0_GGUF, "1k_and_d0", 1, r_idx, state["run_log_1k"])
            _run_llama_step_with_retry("llama_q4_0", Q4_0_GGUF, "decode_1k", 1, r_idx, state["run_log_1k"])
            _run_mlx_step_with_retry("1k", r_idx, state["run_log_1k"])
            _run_llama_step_with_retry("llama_q4_k_m", Q4_KM_GGUF, "1k_and_d0", 1, r_idx, state["run_log_1k"])
            _run_llama_step_with_retry("llama_q4_k_m", Q4_KM_GGUF, "decode_1k", 1, r_idx, state["run_log_1k"])
            _save_state(state, args.out_json)

    # Stage 1B: Alternating 8k end-to-end runs (5 rounds)
    if args.stage in ("all", "e2e_8k"):
        print(f"=== Stage 1B: Alternating 8k Re-Profile ({args.rounds_8k} rounds) ===", flush=True)
        done_rounds_8k = {r["round"] for r in state.get("run_log_8k", []) if r.get("runtime") == "llama_q4_k_m" and r.get("regime_cmd") == "prefill_8k"}
        for r_idx in range(1, args.rounds_8k + 1):
            if args.resume and r_idx in done_rounds_8k:
                continue
            print(f"--- 8k Round {r_idx}/{args.rounds_8k} (Q4_0 -> MLX -> Q4_K_M) ---", flush=True)
            _run_llama_step_with_retry("llama_q4_0", Q4_0_GGUF, "prefill_8k", 1, r_idx, state["run_log_8k"])
            if r_idx in (1, 3, 5):
                _run_llama_step_with_retry("llama_q4_0", Q4_0_GGUF, "decode_8k", 2, r_idx, state["run_log_8k"])
            _run_mlx_step_with_retry("8k", r_idx, state["run_log_8k"])
            _run_llama_step_with_retry("llama_q4_k_m", Q4_KM_GGUF, "prefill_8k", 1, r_idx, state["run_log_8k"])
            if r_idx in (1, 3, 5):
                _run_llama_step_with_retry("llama_q4_k_m", Q4_KM_GGUF, "decode_8k", 2, r_idx, state["run_log_8k"])
            _save_state(state, args.out_json)

    # Stage 2A: llama.cpp per-op test-backend-ops + GGML perf probe
    if args.stage in ("all", "ops_llama"):
        print("=== Stage 2A: llama.cpp Metal MUL_MAT test-backend-ops (Q4_0 & Q4_K, 1k & 8k) ===", flush=True)
        state["ops_llama"] = run_llama_backend_ops_perf(
            quant_types=["Q4_0", "Q4_K"],
            token_counts=[1024, 8192],
            trials=args.llama_op_trials,
            partial_out=_REPO_ROOT / "tmp" / "ops_llama_partial.json",
            settle_thermal=True,
            resume_partial=args.resume,
        )
        state["ggml_perf_probe_q4_0"] = _run_ggml_sched_perf_probe(Q4_0_GGUF)
        _save_state(state, args.out_json)

    # Stage 2B: MLX quantized_matmul matched shapes
    if args.stage in ("all", "ops_mlx"):
        print("=== Stage 2B: MLX quantized_matmul matched shapes (4-bit g64, 1k & 8k) ===", flush=True)
        state["ops_mlx"] = run_mlx_matched_qmm_perf(
            token_counts=[1024, 8192],
            bits=4,
            group_size=64,
            warmup=3,
            repeats=args.mlx_op_repeats,
            partial_out=_REPO_ROOT / "tmp" / "ops_mlx_partial.json",
            settle_thermal=True,
        )
        _save_state(state, args.out_json)

    # Stage 3: Build final aggregated summary + report
    if args.stage in ("all", "report"):
        print("=== Stage 3: Aggregating Stats & Writing Markdown Report ===", flush=True)
        state["post_measurement_telemetry"] = capture_system_telemetry(_REPO_ROOT)
        summary, md_text = build_reprofile_summary_and_md(state)
        state["summary"] = summary
        _save_state(state, args.out_json)
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
        print(f"Wrote {args.out_json} and {args.out_md}", flush=True)
        print(f"VERDICT: {summary['decision']['verdict']} | {summary['decision']['rationale']}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
