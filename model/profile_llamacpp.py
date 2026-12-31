"""Profile Qwen3.5-9B Q4_K_M GGUF via llama.cpp Metal (`llama-bench` + `llama-completion`)."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

# Ensure model package is importable when run as a script
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from model.telemetry import M1_PRO_SPECS, capture_system_telemetry  # noqa: E402

LLAMA_BENCH_BIN = "/opt/homebrew/bin/llama-bench"
LLAMA_COMPLETION_BIN = "/opt/homebrew/bin/llama-completion"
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


def read_gguf_metadata(gguf_path: Path) -> dict[str, Any]:
    """Read GGUF header metadata key-value pairs without loading tensor data."""
    meta: dict[str, Any] = {}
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
            # Filter out huge tokenizer arrays to keep JSON compact
            if not key.startswith("tokenizer.ggml.") or key in (
                "tokenizer.ggml.model",
                "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id",
            ):
                meta[key] = val
    return meta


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
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "results": parsed,
        "parse_error": parse_error,
        "stderr_tail": "\n".join(proc.stderr.splitlines()[-40:]),
        "telemetry_before": before,
        "telemetry_after": after,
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
    avg_ts = float(row["avg_ts"])
    stddev_ts = float(row.get("stddev_ts", 0.0))
    ms_per_token = 1000.0 / avg_ts if avg_ts > 0 else 0.0
    ms_per_layer = ms_per_token / n_layers if n_layers > 0 else 0.0
    out: dict[str, Any] = {
        "n_prompt": int(row.get("n_prompt", 0)),
        "n_gen": int(row.get("n_gen", 0)),
        "n_depth": int(row.get("n_depth", 0)),
        "flash_attn": int(row.get("flash_attn", 0)),
        "avg_ts": round(avg_ts, 3),
        "stddev_ts": round(stddev_ts, 3),
        "samples_ts": row.get("samples_ts", []),
        "ms_per_token": round(ms_per_token, 4),
        "ms_per_layer": round(ms_per_layer, 4),
    }
    if is_decode and ms_per_token > 0 and model_size_bytes > 0:
        achieved_gbs = (model_size_bytes / (ms_per_token / 1000.0)) / 1e9
        out["weight_stream_gbs"] = round(achieved_gbs, 2)
        out["weight_bfu_pct"] = round((achieved_gbs / M1_PRO_SPECS["b_peak_gbs"]) * 100.0, 2)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile Qwen3.5-9B GGUF with llama.cpp Metal")
    parser.add_argument("--model", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--skip-perf-probe", action="store_true")
    args = parser.parse_args()

    gguf_path = args.model.resolve()
    if not gguf_path.exists():
        raise FileNotFoundError(f"GGUF model not found: {gguf_path}")

    file_size_bytes = gguf_path.stat().st_size
    gguf_meta = read_gguf_metadata(gguf_path)
    arch = str(gguf_meta.get("general.architecture", "qwen35"))
    n_layers = int(gguf_meta.get(f"{arch}.block_count", 32))

    # Run 1: prefill at 1k & 8k + baseline decode (d=0)
    run1 = _run_llama_bench_with_fa_fallback(
        ["-m", str(gguf_path), "-p", "1024,8192", "-n", "128", "-r", str(args.repetitions)],
        prefer_fa=True,
    )
    use_fa = int(run1.get("flash_attn_used", 0))

    # Run 2: matched-depth decode at 1k & 8k KV context
    run2 = _run_llama_bench_with_fa_fallback(
        ["-m", str(gguf_path), "-d", "1024,8192", "-p", "0", "-n", "128", "-r", str(args.repetitions)],
        prefer_fa=bool(use_fa),
    )

    # Run 3: optional quick llama-completion Metal perf/metadata probe
    run3 = None if args.skip_perf_probe else _run_perf_probe(gguf_path, use_fa)

    all_rows = (run1.get("results") or []) + (run2.get("results") or [])
    if not all_rows:
        raise RuntimeError("llama-bench produced no JSON rows; inspect stderr in output")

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

    payload: dict[str, Any] = {
        "runtime": "llama.cpp_metal",
        "build_commit": first.get("build_commit"),
        "build_number": first.get("build_number"),
        "gpu_info": first.get("gpu_info"),
        "hardware_specs": M1_PRO_SPECS,
        "gpu_freq_gating_note": "GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).",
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
