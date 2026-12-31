"""Profile Qwen3.5-9B Q4_K_M GGUF via llama.cpp Metal (`llama-bench` + `llama-completion`)."""

from __future__ import annotations

import argparse
import json
import statistics
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

# Ensure model package is importable when run as a script
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from harness.stats import summarize_series  # noqa: E402
from model.telemetry import (  # noqa: E402
    M1_PRO_SPECS,
    capture_system_telemetry,
    evaluate_run_flags,
    summarize_telemetry_delta,
)

_LOCAL_LLAMA_BENCH = _REPO_ROOT / "tmp" / "llama.cpp" / "build_clt" / "bin" / "llama-bench"
_LOCAL_LLAMA_CLI = _REPO_ROOT / "tmp" / "llama.cpp" / "build_clt" / "bin" / "llama-cli"
LLAMA_BENCH_BIN = str(_LOCAL_LLAMA_BENCH) if _LOCAL_LLAMA_BENCH.exists() else "/opt/homebrew/bin/llama-bench"
LLAMA_COMPLETION_BIN = str(_LOCAL_LLAMA_CLI) if _LOCAL_LLAMA_CLI.exists() else "/opt/homebrew/bin/llama-completion"
DEFAULT_GGUF = _REPO_ROOT / "models" / "qwen3.5-9b-gguf" / "Qwen3.5-9B-Q4_K_M.gguf"
DEFAULT_OUT = _REPO_ROOT / "tmp" / "llamacpp_profile.json"

# GGUF value type codes (spec v2/v3)
_GGUF_SCALARS: dict[int, str] = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}


def _read_gguf_string(fh: Any) -> str:
    (length,) = struct.unpack("<Q", fh.read(8))
    return fh.read(length).decode("utf-8", errors="replace")


def _read_gguf_value(fh: Any, vtype: int, max_array_elems: int = 32) -> Any:
    if vtype in _GGUF_SCALARS:
        fmt = _GGUF_SCALARS[vtype]
        return struct.unpack(fmt, fh.read(struct.calcsize(fmt)))[0]
    if vtype == 8:  # STRING
        return _read_gguf_string(fh)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", fh.read(12))
        if elem_type in _GGUF_SCALARS:
            esize = struct.calcsize(_GGUF_SCALARS[elem_type])
            if count <= max_array_elems:
                return [
                    struct.unpack(_GGUF_SCALARS[elem_type], fh.read(esize))[0]
                    for _ in range(count)
                ]
            fh.seek(count * esize, 1)
            return f"<array[{count}] type={elem_type}>"
        if elem_type == 8:
            if count <= max_array_elems:
                return [_read_gguf_string(fh) for _ in range(count)]
            for _ in range(count):
                (length,) = struct.unpack("<Q", fh.read(8))
                fh.seek(length, 1)
            return f"<string_array[{count}]>"
        raise ValueError(f"Unsupported nested GGUF array element type: {elem_type}")
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def _gguf_tensor_stats(gguf_path: Path) -> dict[str, Any]:
    """Read GGUF header + tensor descriptors in O(tensors) to get exact param count and tensor data bytes."""
    meta: dict[str, Any] = {}
    total_params = 0
    tensor_count_parsed = 0
    with gguf_path.open("rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic {magic!r} in {gguf_path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", fh.read(20))
        meta["_header"] = {
            "gguf_version": version,
            "tensor_count": tensor_count,
            "kv_count": kv_count,
        }
        for _ in range(kv_count):
            key = _read_gguf_string(fh)
            (vtype,) = struct.unpack("<I", fh.read(4))
            val = _read_gguf_value(fh, vtype)
            if not key.startswith("tokenizer.ggml.") or key in (
                "tokenizer.ggml.model",
                "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id",
            ):
                meta[key] = val
        # Read tensor info table immediately following KV pairs
        for _ in range(tensor_count):
            _tname = _read_gguf_string(fh)
            (n_dims,) = struct.unpack("<I", fh.read(4))
            dims = struct.unpack(f"<{n_dims}Q", fh.read(8 * n_dims))
            _ttype, _toffset = struct.unpack("<IQ", fh.read(12))
            numel = 1
            for d in dims:
                numel *= int(d)
            total_params += numel
            tensor_count_parsed += 1
        alignment = int(meta.get("general.alignment", 32))
        pos = fh.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment
    tensor_data_bytes = max(0, gguf_path.stat().st_size - data_start)
    return {
        "metadata": meta,
        "tensor_count": tensor_count_parsed,
        "total_params": total_params,
        "data_start_offset": data_start,
        "tensor_data_bytes": tensor_data_bytes,
    }


def read_gguf_metadata(gguf_path: Path) -> dict[str, Any]:
    """Read GGUF header metadata key-value pairs without loading tensor data."""
    return _gguf_tensor_stats(gguf_path)["metadata"]


def _run_llama_bench(cmd: list[str], timeout: int = 1800) -> dict[str, Any]:
    before = capture_system_telemetry(_REPO_ROOT)
    proc = subprocess.run(
        cmd,
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    after = capture_system_telemetry(_REPO_ROOT)
    parsed: list[dict[str, Any]] | None = None
    parse_error: str | None = None
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            parse_error = repr(exc)
    delta = summarize_telemetry_delta(before, after)
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "results": parsed,
        "parse_error": parse_error,
        "stderr_tail": "\n".join(proc.stderr.splitlines()[-40:]),
        "telemetry_before": before,
        "telemetry_after": after,
        "telemetry_summary": delta,
        "flags": evaluate_run_flags(delta),
    }


def _run_llama_bench_with_fa_fallback(base_args: list[str], prefer_fa: bool = True) -> dict[str, Any]:
    if prefer_fa:
        cmd_fa = [LLAMA_BENCH_BIN, *base_args, "-fa", "1", "-o", "json"]
        res = _run_llama_bench(cmd_fa)
        if res["returncode"] == 0 and res["results"]:
            res["flash_attn_used"] = 1
            return res
        # Fallback without -fa 1 and preserve error evidence
        cmd_default = [LLAMA_BENCH_BIN, *base_args, "-o", "json"]
        res_fb = _run_llama_bench(cmd_default)
        res_fb["flash_attn_used"] = 0
        res_fb["fa1_fallback_reason"] = {
            "returncode": res["returncode"],
            "stderr_tail": res["stderr_tail"],
        }
        return res_fb
    cmd_default = [LLAMA_BENCH_BIN, *base_args, "-o", "json"]
    res = _run_llama_bench(cmd_default)
    res["flash_attn_used"] = 0
    return res


def _run_perf_probe(gguf_path: Path, use_fa: int) -> dict[str, Any]:
    """Quick 32-token llama-completion --perf run to capture Metal/prompt/eval stage timings."""
    cmd = [
        LLAMA_COMPLETION_BIN,
        "-m",
        str(gguf_path),
        "-p",
        "Summarize Apple Silicon Metal unified memory architecture in one sentence.",
        "-n",
        "32",
        "-ngl",
        "99",
        "--no-display-prompt",
        "-fa",
        "on" if use_fa else "off",
    ]
    before = capture_system_telemetry(_REPO_ROOT)
    proc = subprocess.run(
        cmd,
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    after = capture_system_telemetry(_REPO_ROOT)
    perf_lines = [
        ln
        for ln in proc.stderr.splitlines()
        if any(
            tok in ln
            for tok in (
                "llama_perf",
                "print_info:",
                "ggml_metal",
                "llm_load_print_meta",
                "eval time",
                "prompt eval",
            )
        )
    ]
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout_preview": proc.stdout[:300],
        "perf_and_meta_lines": perf_lines[-80:],
        "telemetry_before": before,
        "telemetry_after": after,
    }


def _summarize_regime(
    row: dict[str, Any], n_layers: int, model_size_bytes: int, is_decode: bool
) -> dict[str, Any]:
    samples = [float(x) for x in row.get("samples_ts", [])]
    if not samples and "avg_ts" in row:
        samples = [float(row["avg_ts"])]
    stats = summarize_series(samples)
    avg_ts = float(stats["mean"])
    median_ts = float(stats["median"])
    stddev_ts = float(stats["stddev"])
    ms_per_token = 1000.0 / median_ts if median_ts > 0 else 0.0
    ms_per_layer = ms_per_token / n_layers if n_layers > 0 else 0.0
    out: dict[str, Any] = {
        "n_prompt": int(row.get("n_prompt", 0)),
        "n_gen": int(row.get("n_gen", 0)),
        "n_depth": int(row.get("n_depth", 0)),
        "flash_attn": int(row.get("flash_attn", 0)),
        "n": int(stats["n"]),
        "avg_ts": avg_ts,
        "median_ts": median_ts,
        "stddev_ts": stddev_ts,
        "ci_95_low": float(stats["ci_95_low"]),
        "ci_95_high": float(stats["ci_95_high"]),
        "ci_95_half_width": float(stats["ci_95_half_width"]),
        "ci_method": stats["ci_method"],
        "samples_ts": samples,
        "ms_per_token": ms_per_token,
        "ms_per_layer": ms_per_layer,
    }
    if is_decode and ms_per_token > 0 and model_size_bytes > 0:
        achieved_gbs = (model_size_bytes / (ms_per_token / 1000.0)) / 1e9
        out["weight_stream_gbs"] = achieved_gbs
        out["weight_bfu_pct"] = (achieved_gbs / M1_PRO_SPECS["b_peak_gbs"]) * 100.0
    return out


def run_single_llama_regime(
    gguf_path: Path,
    regime: str,
    repetitions: int = 1,
    prefer_fa: bool = True,
    use_probe_warmup_for_8k: bool = True,
) -> dict[str, Any]:
    """Run a single telemetry-bracketed llama-bench regime invocation for alternating low-swap profiling."""
    base: list[str] = ["-m", str(gguf_path), "-r", str(repetitions)]
    if regime == "prefill_1k":
        base += ["-p", "1024", "-n", "0"]
    elif regime == "prefill_8k":
        if use_probe_warmup_for_8k and repetitions == 1:
            # Warm Metal shaders + page in weights via 1 ubatch (512 tok) instead of a full 8192-tok warmup
            base += ["-p", "512,8192", "-n", "0", "--no-warmup"]
        else:
            base += ["-p", "8192", "-n", "0"]
    elif regime == "decode_0":
        base += ["-p", "0", "-n", "128"]
    elif regime == "decode_1k":
        base += ["-d", "1024", "-p", "0", "-n", "128"]
    elif regime == "decode_8k":
        base += ["-d", "8192", "-p", "0", "-n", "128"]
    elif regime == "1k_and_d0":
        base += ["-p", "1024", "-n", "128"]
    else:
        raise ValueError(f"Unknown llama regime: {regime}")
    res = _run_llama_bench_with_fa_fallback(base, prefer_fa=prefer_fa)
    res["requested_regime"] = regime
    res["repetitions"] = repetitions
    return res


def _capture_abi_diagnostic() -> dict[str, Any]:
    """Capture otool -L and llama-completion --version to diagnose host binary/ggml ABI state."""
    ot = subprocess.run(["otool", "-L", LLAMA_BENCH_BIN], capture_output=True, text=True, check=False)
    ver = subprocess.run([LLAMA_COMPLETION_BIN, "--version"], capture_output=True, text=True, check=False)
    ggml_real = str(Path("/opt/homebrew/opt/ggml/lib/libggml-base.0.dylib").resolve())
    return {
        "llama_bench_otool_L": ot.stdout.strip().splitlines(),
        "llama_version_output": (ver.stdout + "\n" + ver.stderr).strip().splitlines(),
        "resolved_libggml_base": ggml_real,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile Qwen3.5-9B GGUF with llama.cpp Metal")
    parser.add_argument("--model", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--skip-perf-probe", action="store_true")
    parser.add_argument("--llama-bench-bin", type=str, default=None)
    parser.add_argument("--llama-cli-bin", type=str, default=None)
    args = parser.parse_args()

    global LLAMA_BENCH_BIN, LLAMA_COMPLETION_BIN
    if args.llama_bench_bin:
        LLAMA_BENCH_BIN = args.llama_bench_bin
    elif _LOCAL_LLAMA_BENCH.exists():
        LLAMA_BENCH_BIN = str(_LOCAL_LLAMA_BENCH)
    if args.llama_cli_bin:
        LLAMA_COMPLETION_BIN = args.llama_cli_bin
    elif _LOCAL_LLAMA_CLI.exists():
        LLAMA_COMPLETION_BIN = str(_LOCAL_LLAMA_CLI)

    source_commit = None
    src_dir = _REPO_ROOT / "tmp" / "llama.cpp"
    if src_dir.exists() and str(src_dir) in LLAMA_BENCH_BIN:
        rev = subprocess.run(["git", "-C", str(src_dir), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        if rev.returncode == 0:
            source_commit = rev.stdout.strip()

    gguf_path = args.model.resolve()
    if not gguf_path.exists():
        raise FileNotFoundError(f"GGUF model not found: {gguf_path}")

    file_size_bytes = gguf_path.stat().st_size
    gguf_stats = _gguf_tensor_stats(gguf_path)
    gguf_meta = gguf_stats["metadata"]
    arch = str(gguf_meta.get("general.architecture", "qwen35"))
    n_layers = int(gguf_meta.get(f"{arch}.block_count", 32))

    # Run 1: prefill at 1k & 8k + baseline decode (d=0)
    run1 = _run_llama_bench_with_fa_fallback(
        ["-m", str(gguf_path), "-p", "1024,8192", "-n", "128", "-r", str(args.repetitions)],
        prefer_fa=True,
    )
    use_fa = int(run1.get("flash_attn_used", 0))

    # Run 2: matched-depth decode at 1k & 8k KV context (only if run1 succeeded, avoiding duplicate crash)
    if run1.get("results"):
        run2 = _run_llama_bench_with_fa_fallback(
            ["-m", str(gguf_path), "-d", "1024,8192", "-p", "0", "-n", "128", "-r", str(args.repetitions)],
            prefer_fa=bool(use_fa),
        )
    else:
        run2 = {"skipped": True, "reason": "run1_failed_no_results"}

    # Run 3: optional quick llama-completion Metal perf/metadata probe
    run3 = None if (args.skip_perf_probe or not run1.get("results")) else _run_perf_probe(gguf_path, use_fa)

    all_rows = (run1.get("results") or []) + (run2.get("results") or [])
    if not all_rows:
        overall_before = run1["telemetry_before"]
        overall_after = run1["telemetry_after"]
        model_size_bytes = int(gguf_stats["tensor_data_bytes"])
        model_n_params = int(gguf_stats["total_params"])
        bpw = (model_size_bytes * 8.0 / model_n_params) if model_n_params > 0 else 0.0
        file_bpw = (file_size_bytes * 8.0 / model_n_params) if model_n_params > 0 else 0.0
        blocked_payload: dict[str, Any] = {
            "runtime": "llama.cpp_metal",
            "status": "blocked_host_abi_mismatch",
            "error_summary": (
                "Homebrew llama.cpp build 9190 (compiled against libggml 0.12.0) aborts against "
                "installed libggml-base.0.27.0.dylib at src/ggml.c:6421 GGML_ASSERT(state->ne[0] == S_v) "
                "in ggml_gated_delta_net during qwen35 graph_reserve."
            ),
            "abi_diagnostic": _capture_abi_diagnostic(),
            "hardware_specs": M1_PRO_SPECS,
            "gpu_freq_gating_note": "GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).",
            "telemetry_summary": summarize_telemetry_delta(overall_before, overall_after),
            "model": {
                "path": str(gguf_path),
                "architecture": arch,
                "n_layers": n_layers,
                "file_size_bytes": file_size_bytes,
                "file_size_gb": round(file_size_bytes / 1e9, 4),
                "file_size_gib": round(file_size_bytes / (1024**3), 4),
                "model_size_bytes": model_size_bytes,
                "model_size_gb": round(model_size_bytes / 1e9, 4),
                "model_size_gib": round(model_size_bytes / (1024**3), 4),
                "model_n_params": model_n_params,
                "bpw_model_size": round(bpw, 4),
                "bpw_file_size": round(file_bpw, 4),
                "gguf_metadata": gguf_meta,
            },
            "regimes": {},
            "runs": {
                "run1_prefill_and_base_decode": run1,
                "run2_matched_depth_decode": run2,
                "run3_perf_probe": run3,
            },
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(blocked_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote diagnostic blocked report to {args.out} ({args.out.stat().st_size:,} B)")
        print("BLOCKER:", blocked_payload["error_summary"])
        return 0

    first = all_rows[0]
    model_size_bytes = int(first.get("model_size", file_size_bytes))
    model_n_params = int(first.get("model_n_params", 0))
    bpw = (model_size_bytes * 8.0 / model_n_params) if model_n_params > 0 else 0.0
    file_bpw = (file_size_bytes * 8.0 / model_n_params) if model_n_params > 0 else 0.0

    regimes: dict[str, Any] = {}
    for row in all_rows:
        np_val = int(row.get("n_prompt", 0))
        ng_val = int(row.get("n_gen", 0))
        nd_val = int(row.get("n_depth", 0))
        if np_val == 1024 and ng_val == 0 and nd_val == 0:
            regimes["prefill_1k"] = _summarize_regime(row, n_layers, model_size_bytes, is_decode=False)
        elif np_val == 8192 and ng_val == 0 and nd_val == 0:
            regimes["prefill_8k"] = _summarize_regime(row, n_layers, model_size_bytes, is_decode=False)
        elif np_val == 0 and ng_val == 128 and nd_val == 0:
            regimes["decode_0"] = _summarize_regime(row, n_layers, model_size_bytes, is_decode=True)
        elif np_val == 0 and ng_val == 128 and nd_val == 1024:
            regimes["decode_1k"] = _summarize_regime(row, n_layers, model_size_bytes, is_decode=True)
        elif np_val == 0 and ng_val == 128 and nd_val == 8192:
            regimes["decode_8k"] = _summarize_regime(row, n_layers, model_size_bytes, is_decode=True)

    overall_before = run1["telemetry_before"]
    overall_after = (run3 or run2)["telemetry_after"]
    payload: dict[str, Any] = {
        "runtime": "llama.cpp_metal",
        "llama_bench_bin": LLAMA_BENCH_BIN,
        "source_commit": source_commit,
        "build_commit": first.get("build_commit"),
        "build_number": first.get("build_number"),
        "gpu_info": first.get("gpu_info"),
        "hardware_specs": M1_PRO_SPECS,
        "gpu_freq_gating_note": "GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).",
        "telemetry_summary": summarize_telemetry_delta(overall_before, overall_after),
        "model": {
            "path": str(gguf_path),
            "model_type": first.get("model_type"),
            "architecture": arch,
            "n_layers": n_layers,
            "file_size_bytes": file_size_bytes,
            "file_size_gb": round(file_size_bytes / 1e9, 4),
            "file_size_gib": round(file_size_bytes / (1024**3), 4),
            "model_size_bytes": model_size_bytes,
            "model_size_gb": round(model_size_bytes / 1e9, 4),
            "model_size_gib": round(model_size_bytes / (1024**3), 4),
            "model_n_params": model_n_params,
            "bpw_model_size": round(bpw, 4),
            "bpw_file_size": round(file_bpw, 4),
            "gguf_metadata": gguf_meta,
        },
        "regimes": regimes,
        "runs": {
            "run1_prefill_and_base_decode": run1,
            "run2_matched_depth_decode": run2,
            "run3_perf_probe": run3,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size:,} B)")
    for name, info in regimes.items():
        print(
            f"  {name:12s}: {info['avg_ts']:8.2f} +/- {info['stddev_ts']:5.2f} tok/s "
            f"| {info['ms_per_token']:7.2f} ms/tok | {info['ms_per_layer']:6.3f} ms/layer"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
