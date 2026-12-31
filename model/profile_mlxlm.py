"""Profile Qwen3.5-9B 4-bit on Apple Silicon Metal via mlx-lm (prompt caching OFF)."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import struct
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
    capture_system_telemetry,
    ensure_clean_site_packages_import,
    evaluate_run_flags,
    summarize_telemetry_delta,
)

# Resolve site-packages `kernels` before importing mlx_lm / transformers.
_IMPORT_HYGIENE = ensure_clean_site_packages_import(_REPO_ROOT)

import mlx.core as mx  # noqa: E402
import mlx_lm  # noqa: E402

DEFAULT_MLX_DIR = _REPO_ROOT / "models" / "qwen3.5-9b-mlx-4bit"
DEFAULT_OUT = _REPO_ROOT / "tmp" / "mlxlm_profile.json"


def _inspect_safetensors_dir(model_dir: Path, bits: int, group_size: int) -> dict[str, Any]:
    """Inspect .safetensors headers in O(tensors) without loading weights into RAM."""
    shard_paths = sorted(model_dir.glob("*.safetensors"))
    total_bytes = 0
    text_bytes = 0
    vision_bytes = 0
    total_logical_params = 0
    text_logical_params = 0
    vision_logical_params = 0
    quantized_tensor_count = 0
    unquantized_tensor_count = 0
    shards_info: list[dict[str, Any]] = []

    pack_factor = 32 // bits if bits > 0 else 1

    for sp in shard_paths:
        fsize = sp.stat().st_size
        total_bytes += fsize
        shards_info.append({"name": sp.name, "bytes": fsize, "gb": round(fsize / 1e9, 4)})
        with sp.open("rb") as fh:
            (hdr_len,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(hdr_len).decode("utf-8"))

        # Identify quantized weights by sibling `.scales` key
        all_keys = {k for k in header.keys() if k != "__metadata__"}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            offsets = meta["data_offsets"]
            t_bytes = int(offsets[1]) - int(offsets[0])
            shape = meta["shape"]
            numel = math.prod(shape) if shape else 1
            is_vision = (
                name.startswith("vision_tower.")
                or name.startswith("model.visual.")
                or name.startswith("visual.")
            )
            if is_vision:
                vision_bytes += t_bytes
            else:
                text_bytes += t_bytes

            # `.scales` and `.biases` are quantization metadata, not logical parameters
            if name.endswith(".scales") or name.endswith(".biases"):
                continue

            prefix = name[: -len(".weight")] if name.endswith(".weight") else ""
            if prefix and f"{prefix}.scales" in all_keys:
                logical = numel * pack_factor
                quantized_tensor_count += 1
            else:
                logical = numel
                unquantized_tensor_count += 1

            total_logical_params += logical
            if is_vision:
                vision_logical_params += logical
            else:
                text_logical_params += logical

    eff_bpw_all = (total_bytes * 8.0 / total_logical_params) if total_logical_params > 0 else 0.0
    eff_bpw_text = (text_bytes * 8.0 / text_logical_params) if text_logical_params > 0 else 0.0
    # Affine quant stores `bits` per weight + fp16/bf16 scale (16b) + bias (16b) per `group_size`
    theoretical_affine_bpw = bits + (32.0 / group_size if group_size > 0 else 0.0)

    return {
        "shards": shards_info,
        "safetensors_total_bytes": total_bytes,
        "safetensors_total_gb": round(total_bytes / 1e9, 4),
        "safetensors_total_gib": round(total_bytes / (1024**3), 4),
        "text_tensor_bytes": text_bytes,
        "text_tensor_gb": round(text_bytes / 1e9, 4),
        "vision_tensor_bytes": vision_bytes,
        "vision_tensor_gb": round(vision_bytes / 1e9, 4),
        "total_logical_params": total_logical_params,
        "text_logical_params": text_logical_params,
        "vision_logical_params": vision_logical_params,
        "quantized_tensor_count": quantized_tensor_count,
        "unquantized_tensor_count": unquantized_tensor_count,
        "effective_bpw_all": round(eff_bpw_all, 4),
        "effective_bpw_text": round(eff_bpw_text, 4),
        "theoretical_affine_bpw": round(theoretical_affine_bpw, 4),
    }


def _make_prompt_tokens(prompt_len: int, vocab_size: int) -> mx.array:
    """Deterministic synthetic token IDs in valid mid-vocab range (no special EOS/BOS tokens)."""
    low = min(1000, max(10, vocab_size // 10))
    span = min(20000, max(100, vocab_size - low - 100))
    ids = [low + ((i * 7919 + 104729) % span) for i in range(prompt_len)]
    return mx.array([ids], dtype=mx.int32)


def _prefill_prompt(model: Any, prompt_ids: mx.array, cache: Any, prefill_step_size: int) -> mx.array:
    """Run prompt prefill matching mlx_lm.generate_step: chunk prompt[:-1] without lm_head logits, then last token."""
    seq_len = int(prompt_ids.shape[1])
    pos = 0
    # Match mlx_lm/generate.py: evaluate only cache state on prefix chunks so lm_head is DCE'd on non-final tokens
    while seq_len - pos > 1:
        n_to_process = min(prefill_step_size, (seq_len - pos) - 1)
        chunk = prompt_ids[:, pos : pos + n_to_process]
        model(chunk, cache=cache)
        mx.eval([c.state for c in cache])
        mx.clear_cache()
        pos += n_to_process
    last_tok = prompt_ids[:, -1:]
    logits = model(last_tok, cache=cache)
    return logits


def _benchmark_context(
    model: Any,
    prompt_len: int,
    gen_tokens: int,
    repeats: int,
    vocab_size: int,
    n_layers: int,
    text_bytes: int,
    prefill_step_size: int,
) -> dict[str, Any]:
    prompt_ids = _make_prompt_tokens(prompt_len, vocab_size)
    pp_samples_ts: list[float] = []
    tg_samples_ts: list[float] = []
    pp_ms_samples: list[float] = []
    tg_ms_samples: list[float] = []
    peak_mem_bytes_list: list[int] = []
    per_repeat_records: list[dict[str, Any]] = []

    before = capture_system_telemetry(_REPO_ROOT)

    for rep_i in range(repeats):
        mx.clear_cache()
        mx.reset_peak_memory()
        cache = model.make_cache()
        rep_before = capture_system_telemetry(_REPO_ROOT)

        # Prefill timing (fresh cache -> prompt caching OFF)
        mx.synchronize()
        t0 = time.perf_counter()
        logits = _prefill_prompt(model, prompt_ids, cache, prefill_step_size)
        next_tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(next_tok)
        mx.synchronize()
        t_pp = time.perf_counter() - t0

        pp_ts = prompt_len / t_pp
        pp_samples_ts.append(pp_ts)
        pp_ms_samples.append((t_pp * 1000.0) / prompt_len)

        # Matched-depth autoregressive decode timing with mlx_lm-style async_eval pipelining
        mx.synchronize()
        t1 = time.perf_counter()
        cur_tok = next_tok
        for _step in range(gen_tokens):
            step_logits = model(cur_tok, cache=cache)
            next_y = mx.argmax(step_logits[:, -1, :], axis=-1, keepdims=True)
            mx.async_eval(next_y)
            cur_tok = next_y
        mx.eval(cur_tok)
        mx.synchronize()
        t_tg = time.perf_counter() - t1

        tg_ts = gen_tokens / t_tg
        tg_samples_ts.append(tg_ts)
        tg_ms_samples.append((t_tg * 1000.0) / gen_tokens)
        peak_b = int(mx.get_peak_memory())
        peak_mem_bytes_list.append(peak_b)

        del cache, logits, cur_tok, next_tok
        mx.clear_cache()

        rep_after = capture_system_telemetry(_REPO_ROOT)
        rep_delta = summarize_telemetry_delta(rep_before, rep_after)
        rep_flags = evaluate_run_flags(rep_delta)
        per_repeat_records.append(
            {
                "repeat_index": rep_i,
                "prefill_ts": pp_ts,
                "prefill_s": t_pp,
                "decode_ts": tg_ts,
                "decode_s": t_tg,
                "peak_memory_bytes": peak_b,
                "telemetry_summary": rep_delta,
                "flags": rep_flags,
            }
        )
        flag_tag = f" FLAGGED({','.join(rep_flags['reasons'])})" if rep_flags["flagged"] else " clean"
        print(
            f"  [ctx={prompt_len} rep {rep_i+1}/{repeats}] pp={pp_ts:.2f} tok/s ({t_pp:.2f}s) "
            f"| tg={tg_ts:.2f} tok/s ({t_tg:.2f}s) "
            f"| peak={peak_b/(1024**3):.2f} GiB{flag_tag}",
            flush=True,
        )

    after = capture_system_telemetry(_REPO_ROOT)
    ctx_delta = summarize_telemetry_delta(before, after)

    pp_stats = summarize_series(pp_samples_ts)
    tg_stats = summarize_series(tg_samples_ts)
    pp_avg = float(pp_stats["mean"])
    pp_med = float(pp_stats["median"])
    pp_std = float(pp_stats["stddev"])
    pp_ms_tok = 1000.0 / pp_med if pp_med > 0 else 0.0
    tg_avg = float(tg_stats["mean"])
    tg_med = float(tg_stats["median"])
    tg_std = float(tg_stats["stddev"])
    tg_ms_tok = 1000.0 / tg_med if tg_med > 0 else 0.0

    tg_weight_gbs = (text_bytes / (tg_ms_tok / 1000.0)) / 1e9 if (text_bytes > 0 and tg_ms_tok > 0) else 0.0
    tg_bfu_pct = (tg_weight_gbs / M1_PRO_SPECS["b_peak_gbs"]) * 100.0
    peak_mem_max = max(peak_mem_bytes_list) if peak_mem_bytes_list else 0

    return {
        "prompt_len": prompt_len,
        "gen_tokens": gen_tokens,
        "repeats": repeats,
        "prefill_step_size": prefill_step_size,
        "prompt_caching": False,
        "prefill": {
            "n": int(pp_stats["n"]),
            "avg_ts": pp_avg,
            "median_ts": pp_med,
            "stddev_ts": pp_std,
            "ci_95_low": float(pp_stats["ci_95_low"]),
            "ci_95_high": float(pp_stats["ci_95_high"]),
            "ci_95_half_width": float(pp_stats["ci_95_half_width"]),
            "ci_method": pp_stats["ci_method"],
            "samples_ts": pp_samples_ts,
            "ms_per_token": pp_ms_tok,
            "ms_per_layer": pp_ms_tok / n_layers,
        },
        "decode": {
            "depth": prompt_len,
            "n": int(tg_stats["n"]),
            "avg_ts": tg_avg,
            "median_ts": tg_med,
            "stddev_ts": tg_std,
            "ci_95_low": float(tg_stats["ci_95_low"]),
            "ci_95_high": float(tg_stats["ci_95_high"]),
            "ci_95_half_width": float(tg_stats["ci_95_half_width"]),
            "ci_method": tg_stats["ci_method"],
            "samples_ts": tg_samples_ts,
            "ms_per_token": tg_ms_tok,
            "ms_per_layer": tg_ms_tok / n_layers,
            "weight_stream_gbs": tg_weight_gbs,
            "weight_bfu_pct": tg_bfu_pct,
        },
        "per_repeat": per_repeat_records,
        "peak_memory_bytes": peak_mem_max,
        "peak_memory_gb": peak_mem_max / 1e9,
        "peak_memory_gib": peak_mem_max / (1024**3),
        "peak_memory_per_repeat_bytes": peak_mem_bytes_list,
        "telemetry_before": before,
        "telemetry_after": after,
        "telemetry_summary": ctx_delta,
        "flags": evaluate_run_flags(ctx_delta),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile Qwen3.5-9B 4-bit with mlx-lm")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MLX_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--gen-tokens", type=int, default=128)
    parser.add_argument("--prefill-step-size", type=int, default=512)
    parser.add_argument("--contexts", type=str, default="1k,8k", help="Comma-separated contexts: 1k,8k")
    parser.add_argument("--skip-8k", action="store_true")
    args = parser.parse_args()

    wanted_contexts = [c.strip().lower() for c in args.contexts.split(",") if c.strip()]
    if args.skip_8k and "8k" in wanted_contexts:
        wanted_contexts.remove("8k")
    run_1k = "1k" in wanted_contexts
    run_8k = "8k" in wanted_contexts

    model_dir = args.model_dir.resolve()
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
    bits = int(quant.get("bits", 4))
    group_size = int(quant.get("group_size", 64))
    text_cfg = cfg.get("text_config", cfg)
    n_layers = int(text_cfg.get("num_hidden_layers", 32))
    vocab_size = int(text_cfg.get("vocab_size", 248320))

    st_info = _inspect_safetensors_dir(model_dir, bits=bits, group_size=group_size)
    if not st_info["shards"]:
        raise FileNotFoundError(f"No .safetensors shards found in {model_dir}")

    load_before = capture_system_telemetry(_REPO_ROOT)
    t_load0 = time.perf_counter()
    model, _tokenizer = mlx_lm.load(str(model_dir))
    model.eval()
    mx.synchronize()
    load_s = time.perf_counter() - t_load0
    load_after = capture_system_telemetry(_REPO_ROOT)

    print(f"Loaded {model_dir.name} in {load_s:.2f}s; running warmup...", flush=True)
    # Short warmup to compile Metal shaders (not timed)
    warm_cache = model.make_cache()
    warm_ids = _make_prompt_tokens(64, vocab_size)
    warm_logits = model(warm_ids, cache=warm_cache)
    tok = mx.argmax(warm_logits[:, -1, :], axis=-1, keepdims=True)
    mx.eval(tok)
    for _ in range(4):
        warm_logits = model(tok, cache=warm_cache)
        tok = mx.argmax(warm_logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(tok)
    mx.synchronize()
    del warm_cache, warm_logits, tok
    mx.clear_cache()
    print(f"Warmup complete; starting contexts={wanted_contexts}...", flush=True)

    ctx_1k: dict[str, Any] | None = None
    ctx_8k: dict[str, Any] | None = None

    def _build_payload(c1k: dict[str, Any] | None, c8k: dict[str, Any] | None) -> dict[str, Any]:
        last_ctx = c8k or c1k
        last_after = last_ctx["telemetry_after"] if last_ctx else load_after
        regimes: dict[str, Any] = {}
        contexts: dict[str, Any] = {}
        if c1k is not None:
            regimes["prefill_1k"] = c1k["prefill"]
            regimes["decode_1k"] = c1k["decode"]
            contexts["ctx_1k"] = c1k
        if c8k is not None:
            regimes["prefill_8k"] = c8k["prefill"]
            regimes["decode_8k"] = c8k["decode"]
            contexts["ctx_8k"] = c8k
        return {
            "runtime": "mlx_lm",
            "mlx_lm_version": getattr(mlx_lm, "__version__", "unknown"),
            "mlx_device": str(mx.default_device()),
            "import_hygiene": _IMPORT_HYGIENE,
            "hardware_specs": M1_PRO_SPECS,
            "gpu_freq_gating_note": "GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).",
            "telemetry_summary": summarize_telemetry_delta(load_before, last_after),
            "model": {
                "path": str(model_dir),
                "model_type": cfg.get("model_type"),
                "architectures": cfg.get("architectures"),
                "n_layers": n_layers,
                "vocab_size": vocab_size,
                "quantization": quant,
                "load_time_s": round(load_s, 3),
                **st_info,
            },
            "load_telemetry": {"before": load_before, "after": load_after},
            "regimes": regimes,
            "contexts": contexts,
        }

    if run_1k:
        ctx_1k = _benchmark_context(
            model=model,
            prompt_len=1024,
            gen_tokens=args.gen_tokens,
            repeats=args.repeats,
            vocab_size=vocab_size,
            n_layers=n_layers,
            text_bytes=st_info["text_tensor_bytes"],
            prefill_step_size=args.prefill_step_size,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(_build_payload(ctx_1k, None), indent=2) + "\n", encoding="utf-8")
        print(f"Saved partial 1k JSON to {args.out}", flush=True)

    if run_8k:
        ctx_8k = _benchmark_context(
            model=model,
            prompt_len=8192,
            gen_tokens=args.gen_tokens,
            repeats=args.repeats,
            vocab_size=vocab_size,
            n_layers=n_layers,
            text_bytes=st_info["text_tensor_bytes"],
            prefill_step_size=args.prefill_step_size,
        )

    payload = _build_payload(ctx_1k, ctx_8k)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size:,} B)")
    for name, info in payload["regimes"].items():
        print(
            f"  {name:12s}: {info['avg_ts']:8.2f} +/- {info['stddev_ts']:5.2f} tok/s "
            f"| {info['ms_per_token']:7.2f} ms/tok | {info['ms_per_layer']:6.3f} ms/layer"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
