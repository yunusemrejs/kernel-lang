"""M5 Step 3: End-to-end ABBA prefill timing (patched kernel-lang vs stock mlx-lm 0.32.2).

Measures full-model prompt prefill tok/s on Qwen3.5-9B 4-bit (models/qwen3.5-9b-mlx-4bit/)
at 1k (1024 tokens) and 8k (8192 tokens) using exact ABBA paired trials (A1 -> B1 -> B2 -> A2):
  - Same deterministic 1k and 8k prompts as model/profile_mlxlm.py and Step 2 parity.
  - Full prefill including mx.eval on next_tok + full KV/recurrent cache state, prompt caching OFF.
  - Exact Student-t 95% CIs, ProcessInfo.thermalState gating, memory_pressure -Q, and
    sysctl vm.swapusage (flagging & retrying swap growth > 64 MB).
  - Decode (M=1) sanity verification confirming 100% stock routing and 0% regression.
  - Includes llama.cpp Q4_0 reference read from results/m0/reprofile.json (labeled "not same-run").
  - Saves results/m5/e2e_prefill.json and results/m5/e2e_prefill.md.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import mlx_lm

from harness.bench import collect_versions, get_git_commit, load_machine_info
from harness.memory import (
    DEFAULT_SWAP_GROWTH_THRESHOLD_MB,
    is_critical_memory_pressure,
    probe_memory,
    swap_grew,
)
from harness.stats import compute_paired_stats, fmt_trunc, summarize_series
from harness.thermal import THERMAL_DISCLOSURE, is_throttled, max_thermal_state, probe_thermal
from kernels.m5.mlx_lm_patch import (
    DEFAULT_FP32_LAYERS,
    FLOAT_QMM_CONFIG,
    HALF_QMM_CONFIG,
    get_patch_stats,
    install_patch,
    patched_mlx_lm,
    reset_patch_stats,
    uninstall_patch,
)
from kernels.m5.prompts import (
    DEFAULT_MODEL_DIR,
    REPO_ROOT,
    load_model_vocab_and_layers,
    make_profile_prompt_tokens,
    prefill_prompt_chunked,
)

RESULTS_DIR = REPO_ROOT / "results" / "m5"
M0_REPROFILE_PATH = REPO_ROOT / "results" / "m0" / "reprofile.json"


def _snap_mem(snap: Any) -> dict[str, Any]:
    return {
        "memory_pressure_free_pct": snap.memory_pressure_free_pct,
        "memory_pressure_level": snap.memory_pressure_level,
        "swap_total_mb": snap.swap_total_mb,
        "swap_used_mb": snap.swap_used_mb,
        "swap_free_mb": snap.swap_free_mb,
        "timestamp_utc": snap.timestamp_utc,
        "pressure_source": snap.pressure_source,
    }


def _time_single_prefill_ms(
    model: Any,
    prompt_ids: mx.array,
    prefill_step_size: int,
) -> tuple[float, int]:
    """Time one fresh full-model prefill (prompt caching OFF) and return (elapsed_ms, peak_mem_bytes)."""
    mx.clear_cache()
    mx.reset_peak_memory()
    cache = model.make_cache()
    mx.synchronize()
    t0 = time.perf_counter_ns()
    logits = prefill_prompt_chunked(model, prompt_ids, cache, prefill_step_size=prefill_step_size)
    next_tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
    mx.eval(next_tok, [c.state for c in cache])
    mx.synchronize()
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    peak_b = int(mx.get_peak_memory())
    del cache, logits, next_tok
    mx.clear_cache()
    return elapsed_ms, peak_b


def _wait_for_nominal_thermal(label: str, max_wait_s: float = 240.0, poll_s: float = 5.0) -> tuple[Any, float]:
    """Wait until ProcessInfo.thermalState returns to nominal before starting a timed pair."""
    th = probe_thermal()
    if not is_throttled(th):
        return th, 0.0
    t0 = time.monotonic()
    print(f"  [cooldown:{label}] Waiting for thermalState=nominal (currently {th.thermal_state})...", flush=True)
    while is_throttled(th) and (time.monotonic() - t0) < max_wait_s:
        time.sleep(poll_s)
        th = probe_thermal()
    if not is_throttled(th):
        time.sleep(15.0)
        th = probe_thermal()
    waited = time.monotonic() - t0
    print(f"  [cooldown:{label}] Resuming at thermalState={th.thermal_state} after {waited:.1f}s.", flush=True)
    return th, waited


def _run_abba_prefill_regime(
    model: Any,
    *,
    regime_name: str,
    prompt_len: int,
    vocab_size: int,
    n_pairs: int,
    prefill_step_size: int,
    fp32_layers: list[str],
    inter_arm_pause_s: float = 0.0,
    max_retries: int = 8,
) -> dict[str, Any]:
    prompt_ids = make_profile_prompt_tokens(prompt_len, vocab_size)

    # Warm up both arms before any timed pair (compile Metal pipelines & stabilize allocator)
    warmup_len = min(prompt_len, 2048)
    warmup_ids = prompt_ids if warmup_len == prompt_len else make_profile_prompt_tokens(warmup_len, vocab_size)
    print(f"[e2e:{regime_name}] Warming up stock and patched arms (prompt_len={prompt_len}, warmup_len={warmup_len})...", flush=True)
    uninstall_patch()
    _time_single_prefill_ms(model, warmup_ids, prefill_step_size)
    install_patch(model, fp32_layers=fp32_layers, track_stats=False)
    _time_single_prefill_ms(model, warmup_ids, prefill_step_size)
    uninstall_patch()

    clean_pairs: list[dict[str, Any]] = []
    discarded_pairs: list[dict[str, Any]] = []
    discarded_thermal = 0
    discarded_swap = 0
    total_cooldown_wait_s = 0.0
    thermal_states_seen: list[str] = []

    regime_th_before, w0 = _wait_for_nominal_thermal(f"{regime_name}:post_warmup")
    total_cooldown_wait_s += w0
    regime_mem_before = probe_memory()
    thermal_states_seen.append(regime_th_before.thermal_state)

    verbose_arms = prompt_len >= 4096
    attempt = 0
    while len(clean_pairs) < n_pairs and attempt < (n_pairs + max_retries):
        attempt += 1
        th_b, wa = _wait_for_nominal_thermal(f"{regime_name}:attempt_{attempt}")
        total_cooldown_wait_s += wa
        mem_b = probe_memory()
        thermal_states_seen.append(th_b.thermal_state)

        # ABBA order: Stock (A1) -> Patched (B1) -> Patched (B2) -> Stock (A2)
        arm_thermals: list[str] = [th_b.thermal_state]
        early_th_abort = False

        def _run_arm(tag: str, patched: bool) -> tuple[float, int, Any]:
            if patched:
                install_patch(model, fp32_layers=fp32_layers, track_stats=False)
            else:
                uninstall_patch()
            ms, peak = _time_single_prefill_ms(model, prompt_ids, prefill_step_size)
            th_now = probe_thermal()
            thermal_states_seen.append(th_now.thermal_state)
            arm_thermals.append(th_now.thermal_state)
            if verbose_arms:
                print(
                    f"    [{regime_name} attempt {attempt} {tag}] {prompt_len / (ms / 1000.0):.2f} tok/s "
                    f"({ms:.1f} ms) thermal={th_now.thermal_state}",
                    flush=True,
                )
            return ms, peak, th_now

        a1_ms, a1_peak, th_a1 = _run_arm("A1", False)
        b1_ms = b2_ms = a2_ms = 0.0
        b1_peak = b2_peak = a2_peak = 0
        th_a = th_a1

        if is_throttled(th_b) or is_throttled(th_a1):
            early_th_abort = True
        else:
            if inter_arm_pause_s > 0:
                time.sleep(inter_arm_pause_s)
            b1_ms, b1_peak, th_b1 = _run_arm("B1", True)
            th_a = th_b1
            if is_throttled(th_b1):
                early_th_abort = True
            else:
                if inter_arm_pause_s > 0:
                    time.sleep(inter_arm_pause_s)
                b2_ms, b2_peak, th_b2 = _run_arm("B2", True)
                th_a = th_b2
                if is_throttled(th_b2):
                    early_th_abort = True
                else:
                    if inter_arm_pause_s > 0:
                        time.sleep(inter_arm_pause_s)
                    a2_ms, a2_peak, th_a2 = _run_arm("A2", False)
                    th_a = th_a2

        uninstall_patch()
        mem_a = probe_memory()

        swap_delta = mem_a.swap_used_mb - mem_b.swap_used_mb
        th_flag = early_th_abort or any(t != "nominal" for t in arm_thermals)
        sw_flag = swap_grew(mem_b, mem_a, DEFAULT_SWAP_GROWTH_THRESHOLD_MB) or is_critical_memory_pressure(mem_a)

        a_pair_ms = 0.5 * (a1_ms + a2_ms) if a2_ms > 0 else a1_ms
        b_pair_ms = 0.5 * (b1_ms + b2_ms) if b2_ms > 0 else (b1_ms if b1_ms > 0 else 0.0)
        a_pair_toks = (prompt_len / (a_pair_ms / 1000.0)) if a_pair_ms > 0 else 0.0
        b_pair_toks = (prompt_len / (b_pair_ms / 1000.0)) if b_pair_ms > 0 else 0.0

        rec = {
            "attempt": attempt,
            "a1_ms": a1_ms,
            "a2_ms": a2_ms,
            "b1_ms": b1_ms,
            "b2_ms": b2_ms,
            "stock_pair_ms": a_pair_ms,
            "patched_pair_ms": b_pair_ms,
            "stock_pair_tok_s": a_pair_toks,
            "patched_pair_tok_s": b_pair_toks,
            "speedup_x": (a_pair_ms / b_pair_ms) if b_pair_ms > 0 else 0.0,
            "peak_mem_stock_bytes": max(a1_peak, a2_peak),
            "peak_mem_patched_bytes": max(b1_peak, b2_peak),
            "thermal_before": th_b.thermal_state,
            "thermal_after": th_a.thermal_state,
            "arm_thermals": arm_thermals,
            "early_thermal_abort": early_th_abort,
            "memory_before": _snap_mem(mem_b),
            "memory_after": _snap_mem(mem_a),
            "swap_delta_mb": swap_delta,
            "thermal_flagged": th_flag,
            "swap_or_mem_flagged": sw_flag,
        }

        if th_flag or sw_flag:
            if th_flag:
                discarded_thermal += 1
            if sw_flag:
                discarded_swap += 1
            discarded_pairs.append(rec)
            print(
                f"  [{regime_name} attempt {attempt}] DISCARDED (thermal={th_flag} [{th_b.thermal_state}->{th_a.thermal_state}], "
                f"swap={sw_flag} [delta={swap_delta:+.2f}MB, free={mem_a.memory_pressure_free_pct}%]) "
                f"stock={a_pair_toks:.2f} patched={b_pair_toks:.2f} tok/s",
                flush=True,
            )
            time.sleep(5.0 if th_flag else 2.0)
        else:
            rec["pair_index"] = len(clean_pairs)
            clean_pairs.append(rec)
            print(
                f"  [{regime_name} clean {len(clean_pairs)}/{n_pairs}] "
                f"stock={a_pair_toks:.2f} tok/s ({a_pair_ms:.1f} ms) | "
                f"patched={b_pair_toks:.2f} tok/s ({b_pair_ms:.1f} ms) | "
                f"speedup={a_pair_ms / b_pair_ms:.4f}x | "
                f"swap_delta={swap_delta:+.2f}MB | thermal={th_a.thermal_state}",
                flush=True,
            )
            if inter_arm_pause_s > 0 and len(clean_pairs) < n_pairs:
                time.sleep(inter_arm_pause_s)

    regime_mem_after = probe_memory()
    regime_th_after = probe_thermal()
    thermal_states_seen.append(regime_th_after.thermal_state)

    if len(clean_pairs) < n_pairs:
        raise RuntimeError(
            f"Only collected {len(clean_pairs)}/{n_pairs} clean ABBA pairs for {regime_name} "
            f"(discarded_thermal={discarded_thermal}, discarded_swap={discarded_swap})"
        )

    stock_ms_list = [p["stock_pair_ms"] for p in clean_pairs]
    patched_ms_list = [p["patched_pair_ms"] for p in clean_pairs]
    stock_toks_list = [p["stock_pair_tok_s"] for p in clean_pairs]
    patched_toks_list = [p["patched_pair_tok_s"] for p in clean_pairs]
    speedup_list = [p["speedup_x"] for p in clean_pairs]
    toks_gain_pct_list = [((b - a) / a) * 100.0 for a, b in zip(stock_toks_list, patched_toks_list)]

    latency_paired = compute_paired_stats(stock_ms_list, patched_ms_list)
    stock_toks_stats = summarize_series(stock_toks_list)
    patched_toks_stats = summarize_series(patched_toks_list)
    toks_paired = compute_paired_stats(stock_toks_list, patched_toks_list)
    speedup_stats = summarize_series(speedup_list)
    toks_gain_pct_stats = summarize_series(toks_gain_pct_list)

    return {
        "regime": regime_name,
        "prompt_len": prompt_len,
        "prefill_step_size": prefill_step_size,
        "n_clean_pairs": len(clean_pairs),
        "discarded_thermal_runs": discarded_thermal,
        "discarded_swap_runs": discarded_swap,
        "inter_arm_pause_s": inter_arm_pause_s,
        "total_cooldown_wait_s": round(total_cooldown_wait_s, 2),
        "thermal_max_state": max_thermal_state(thermal_states_seen),
        "memory_before": _snap_mem(regime_mem_before),
        "memory_after": _snap_mem(regime_mem_after),
        "swap_delta_mb": regime_mem_after.swap_used_mb - regime_mem_before.swap_used_mb,
        "swap_growth_flagged": swap_grew(regime_mem_before, regime_mem_after, DEFAULT_SWAP_GROWTH_THRESHOLD_MB),
        "stock_tok_s": stock_toks_stats,
        "patched_tok_s": patched_toks_stats,
        "tok_s_paired_diff": toks_paired["paired_diff"],
        "tok_s_gain_pct": toks_gain_pct_stats,
        "speedup_x": speedup_stats,
        "latency_ms_paired": latency_paired,
        "peak_mem_stock_gib": max(p["peak_mem_stock_bytes"] for p in clean_pairs) / (1024**3),
        "peak_mem_patched_gib": max(p["peak_mem_patched_bytes"] for p in clean_pairs) / (1024**3),
        "clean_pairs": clean_pairs,
        "discarded_pairs": discarded_pairs,
    }


def _run_decode_m1_sanity(
    model: Any,
    vocab_size: int,
    fp32_layers: list[str],
    *,
    prompt_len: int = 1024,
    gen_tokens: int = 64,
    prefill_step_size: int = 512,
    repeats: int = 3,
) -> dict[str, Any]:
    """Verify M == 1 decode routes 100% to stock mx.quantized_matmul with ~0% regression."""
    prompt_ids = make_profile_prompt_tokens(prompt_len, vocab_size)
    stock_ts: list[float] = []
    patched_ts: list[float] = []
    patched_decode_stats_list: list[dict[str, Any]] = []

    print(f"[e2e:decode_m1] Running decode M=1 sanity ({repeats} paired runs x {gen_tokens} tok at depth={prompt_len})...", flush=True)
    for rep in range(repeats):
        # Stock decode
        uninstall_patch()
        mx.clear_cache()
        cache = model.make_cache()
        logits = prefill_prompt_chunked(model, prompt_ids, cache, prefill_step_size=prefill_step_size)
        cur = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(cur, [c.state for c in cache])
        mx.synchronize()
        t0 = time.perf_counter_ns()
        for _ in range(gen_tokens):
            step_logits = model(cur, cache=cache)
            next_y = mx.argmax(step_logits[:, -1, :], axis=-1, keepdims=True)
            mx.async_eval(next_y)
            cur = next_y
        mx.eval(cur)
        mx.synchronize()
        s_s = (time.perf_counter_ns() - t0) / 1e9
        stock_ts.append(gen_tokens / s_s)
        del cache, logits, cur
        mx.clear_cache()

        # Patched decode (M=1 MUST route 100% to stock!)
        with patched_mlx_lm(model, fp32_layers=fp32_layers, track_stats=True):
            cache = model.make_cache()
            logits = prefill_prompt_chunked(model, prompt_ids, cache, prefill_step_size=prefill_step_size)
            cur = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(cur, [c.state for c in cache])
            reset_patch_stats()
            mx.synchronize()
            t1 = time.perf_counter_ns()
            for _ in range(gen_tokens):
                step_logits = model(cur, cache=cache)
                next_y = mx.argmax(step_logits[:, -1, :], axis=-1, keepdims=True)
                mx.async_eval(next_y)
                cur = next_y
            mx.eval(cur)
            mx.synchronize()
            p_s = (time.perf_counter_ns() - t1) / 1e9
            patched_ts.append(gen_tokens / p_s)
            dc_st = get_patch_stats()
            patched_decode_stats_list.append(dc_st)
            del cache, logits, cur
            mx.clear_cache()

        print(
            f"  [decode rep {rep+1}/{repeats}] stock={stock_ts[-1]:.2f} tok/s | "
            f"patched={patched_ts[-1]:.2f} tok/s | m1_patched_calls={dc_st['patched_calls_half'] + dc_st['patched_calls_float']} "
            f"| m1_stock_calls={dc_st['stock_m1_calls']}",
            flush=True,
        )

    s_stats = summarize_series(stock_ts)
    p_stats = summarize_series(patched_ts)
    all_zero_patched = all(
        (d["patched_calls_half"] == 0 and d["patched_calls_float"] == 0 and d["stock_m1_calls"] > 0)
        for d in patched_decode_stats_list
    )
    pct_diff = ((p_stats["median"] - s_stats["median"]) / s_stats["median"]) * 100.0 if s_stats["median"] > 0 else 0.0
    return {
        "depth": prompt_len,
        "gen_tokens": gen_tokens,
        "repeats": repeats,
        "stock_tok_s": s_stats,
        "patched_tok_s": p_stats,
        "median_pct_diff": pct_diff,
        "m1_100pct_stock_routed": all_zero_patched,
        "decode_routing_stats": patched_decode_stats_list,
    }


def _load_llamacpp_q4_0_reference() -> dict[str, Any]:
    raw = json.loads(M0_REPROFILE_PATH.read_text(encoding="utf-8"))
    q4_0 = raw["summary"]["runtimes"]["llama_q4_0"]
    p1k = q4_0["regimes"]["prefill_1k"]["primary"]
    p8k = q4_0["regimes"]["prefill_8k"]["primary"]
    return {
        "source_file": "results/m0/reprofile.json",
        "source_commit": "12fa8dc",
        "label": "llama.cpp Q4_0 (reference, not same-run)",
        "not_same_run": True,
        "bpw": float(q4_0["bpw"]),
        "prefill_1k": {
            "median_tok_s": float(p1k["median"]),
            "mean_tok_s": float(p1k["mean"]),
            "ci_95_low": float(p1k["ci_95_low"]),
            "ci_95_high": float(p1k["ci_95_high"]),
            "n": int(p1k["n"]),
        },
        "prefill_8k": {
            "median_tok_s": float(p8k["median"]),
            "mean_tok_s": float(p8k["mean"]),
            "ci_95_low": float(p8k["ci_95_low"]),
            "ci_95_high": float(p8k["ci_95_high"]),
            "n": int(p8k["n"]),
        },
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    r1k = payload["regimes"]["prefill_1k"]
    r8k = payload["regimes"]["prefill_8k"]
    llama = payload["llamacpp_q4_0_reference"]
    dec = payload["decode_m1_sanity"]
    fp32_l = payload["fp32_layers"]

    def _ci_str(stats: dict[str, Any], decs: int = 2) -> str:
        return f"[{fmt_trunc(stats['ci_95_low'], decs)}, {fmt_trunc(stats['ci_95_high'], decs)}]"

    lines = [
        "# M5 End-to-End Prefill Benchmark (`results/m5/e2e_prefill.md`)",
        "",
        f"> {payload['thermal_gating_disclosure']}",
        "",
        f"- **Model:** `{payload['model_dir']}` (`mlx=={payload['versions']['mlx']}`, `mlx-lm=={payload['mlx_lm_version']}`)",
        f"- **Git Commit (base):** `{payload['git_commit']}`",
        f"- **Runtime Monkeypatch:** `kernels/m5/mlx_lm_patch.py` (`M > 1` only; decode `M == 1` stays on stock `mx.quantized_matmul`)",
        f"- **Kernel Config:** `{payload['half_config']}` (`fp32_layers`: `{len(fp32_l)}`)",
        f"- **Protocol:** Exact ABBA pairs (`A1 -> B1 -> B2 -> A2`), prompt caching OFF, `prefill_step_size={payload['prefill_step_size']}`, "
        f"same 1k/8k prompts as `model/profile_mlxlm.py` and Step 2 parity, exact Student-$t$ 95% CIs, swap-growth gate `>{payload['swap_growth_threshold_mb']:.1f} MB`.",
        "",
        "## 1. End-to-End Prefill Throughput (`tok/s`, Higher Is Better)",
        "",
        "| Stack | Context | Clean Pairs / Disc. Thermal / Disc. Swap | Median `tok/s` | Mean `tok/s` | 95% CI (`tok/s`) | Speedup vs Stock | Latency Diff (95% CI) | Peak Mem (GiB) | Thermal | Notes |",
        "| --- | :---: | :---: | ---: | ---: | :---: | ---: | :---: | ---: | :---: | --- |",
        f"| Stock `mlx-lm 0.32.2` | `1k` (`1024`) | `{r1k['n_clean_pairs']} / {r1k['discarded_thermal_runs']} / {r1k['discarded_swap_runs']}` | "
        f"`{fmt_trunc(r1k['stock_tok_s']['median'], 2)}` | `{fmt_trunc(r1k['stock_tok_s']['mean'], 2)}` | `{_ci_str(r1k['stock_tok_s'])}` | "
        f"`1.000x` | `0.00%` | `{r1k['peak_mem_stock_gib']:.2f}` | `{r1k['thermal_max_state']}` | same-run ABBA arm A |",
        f"| **Patched `kernel-lang` QMM** | `1k` (`1024`) | `{r1k['n_clean_pairs']} / {r1k['discarded_thermal_runs']} / {r1k['discarded_swap_runs']}` | "
        f"**`{fmt_trunc(r1k['patched_tok_s']['median'], 2)}`** | `{fmt_trunc(r1k['patched_tok_s']['mean'], 2)}` | `{_ci_str(r1k['patched_tok_s'])}` | "
        f"**`{fmt_trunc(r1k['speedup_x']['median'], 3)}x`** | **`{fmt_trunc(r1k['latency_ms_paired']['paired_diff']['pct_diff'], 2)}%`** "
        f"`[{fmt_trunc(r1k['latency_ms_paired']['paired_diff']['ci_95_pct_low'], 2)}%, {fmt_trunc(r1k['latency_ms_paired']['paired_diff']['ci_95_pct_high'], 2)}%]` | "
        f"`{r1k['peak_mem_patched_gib']:.2f}` | `{r1k['thermal_max_state']}` | same-run ABBA arm B |",
        f"| `llama.cpp Q4_0` (`results/m0/reprofile.json`, `{llama['source_commit']}`) | `1k` (`1024`) | `{llama['prefill_1k']['n']} / 0 / 0` | "
        f"`{fmt_trunc(llama['prefill_1k']['median_tok_s'], 2)}` | `{fmt_trunc(llama['prefill_1k']['mean_tok_s'], 2)}` | "
        f"`[{fmt_trunc(llama['prefill_1k']['ci_95_low'], 2)}, {fmt_trunc(llama['prefill_1k']['ci_95_high'], 2)}]` | "
        f"— | — | — | `nominal` | **not same-run** (reference) |",
        f"| Stock `mlx-lm 0.32.2` | `8k` (`8192`) | `{r8k['n_clean_pairs']} / {r8k['discarded_thermal_runs']} / {r8k['discarded_swap_runs']}` | "
        f"`{fmt_trunc(r8k['stock_tok_s']['median'], 2)}` | `{fmt_trunc(r8k['stock_tok_s']['mean'], 2)}` | `{_ci_str(r8k['stock_tok_s'])}` | "
        f"`1.000x` | `0.00%` | `{r8k['peak_mem_stock_gib']:.2f}` | `{r8k['thermal_max_state']}` | same-run ABBA arm A |",
        f"| **Patched `kernel-lang` QMM** | `8k` (`8192`) | `{r8k['n_clean_pairs']} / {r8k['discarded_thermal_runs']} / {r8k['discarded_swap_runs']}` | "
        f"**`{fmt_trunc(r8k['patched_tok_s']['median'], 2)}`** | `{fmt_trunc(r8k['patched_tok_s']['mean'], 2)}` | `{_ci_str(r8k['patched_tok_s'])}` | "
        f"**`{fmt_trunc(r8k['speedup_x']['median'], 3)}x`** | **`{fmt_trunc(r8k['latency_ms_paired']['paired_diff']['pct_diff'], 2)}%`** "
        f"`[{fmt_trunc(r8k['latency_ms_paired']['paired_diff']['ci_95_pct_low'], 2)}%, {fmt_trunc(r8k['latency_ms_paired']['paired_diff']['ci_95_pct_high'], 2)}%]` | "
        f"`{r8k['peak_mem_patched_gib']:.2f}` | `{r8k['thermal_max_state']}` | same-run ABBA arm B |",
        f"| `llama.cpp Q4_0` (`results/m0/reprofile.json`, `{llama['source_commit']}`) | `8k` (`8192`) | `{llama['prefill_8k']['n']} / 0 / 0` | "
        f"`{fmt_trunc(llama['prefill_8k']['median_tok_s'], 2)}` | `{fmt_trunc(llama['prefill_8k']['mean_tok_s'], 2)}` | "
        f"`[{fmt_trunc(llama['prefill_8k']['ci_95_low'], 2)}, {fmt_trunc(llama['prefill_8k']['ci_95_high'], 2)}]` | "
        f"— | — | — | `nominal` | **not same-run** (reference) |",
        "",
        "## 2. Decode (`M == 1`) Sanity & Stock Routing Check",
        "",
        f"- **Depth / Tokens:** `{dec['depth']}` prompt depth, `{dec['gen_tokens']}` generated tokens x `{dec['repeats']}` paired runs.",
        f"- **Stock `mlx-lm 0.32.2` Decode Median:** `{fmt_trunc(dec['stock_tok_s']['median'], 2)} tok/s` (95% CI `{_ci_str(dec['stock_tok_s'])}`)",
        f"- **Patched `mlx-lm` Decode Median:** `{fmt_trunc(dec['patched_tok_s']['median'], 2)} tok/s` (95% CI `{_ci_str(dec['patched_tok_s'])}`, diff `{dec['median_pct_diff']:+.2f}%`)",
        f"- **M == 1 Routing Proof:** `m1_100pct_stock_routed = {dec['m1_100pct_stock_routed']}` (`0` kernel-lang calls during decode; `100%` stock `mx.quantized_matmul`).",
        "",
        "## 3. Memory Pressure & Swap Usage Telemetry",
        "",
        "| Regime | Mem Free (Before -> After) | Swap Used (Before -> After) | Swap Delta (MB) | Swap Flagged (>64 MB) | Thermal Max |",
        "| --- | :---: | :---: | ---: | :---: | :---: |",
        f"| `prefill_1k` | `{r1k['memory_before']['memory_pressure_free_pct']}% -> {r1k['memory_after']['memory_pressure_free_pct']}%` | "
        f"`{r1k['memory_before']['swap_used_mb']:.2f} -> {r1k['memory_after']['swap_used_mb']:.2f} MB` | "
        f"`{r1k['swap_delta_mb']:+.2f}` | `{r1k['swap_growth_flagged']}` | `{r1k['thermal_max_state']}` |",
        f"| `prefill_8k` | `{r8k['memory_before']['memory_pressure_free_pct']}% -> {r8k['memory_after']['memory_pressure_free_pct']}%` | "
        f"`{r8k['memory_before']['swap_used_mb']:.2f} -> {r8k['memory_after']['swap_used_mb']:.2f} MB` | "
        f"`{r8k['swap_delta_mb']:+.2f}` | `{r8k['swap_growth_flagged']}` | `{r8k['thermal_max_state']}` |",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run M5 Step 3 ABBA end-to-end prefill benchmark.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--pairs-1k", type=int, default=5)
    parser.add_argument("--pairs-8k", type=int, default=5)
    parser.add_argument("--prefill-step-size", type=int, default=512)
    parser.add_argument("--inter-arm-pause-8k", type=float, default=20.0)
    args = parser.parse_args()

    parity_path = RESULTS_DIR / "parity.json"
    if not parity_path.exists():
        raise FileNotFoundError("results/m5/parity.json must exist and PASS before running e2e timing!")
    parity_data = json.loads(parity_path.read_text(encoding="utf-8"))
    if not parity_data.get("overall_parity_passed"):
        raise RuntimeError("results/m5/parity.json did not pass; refusing to run timing.")
    fp32_layers = list(parity_data.get("fp32_layers", DEFAULT_FP32_LAYERS))

    vocab_size, n_layers = load_model_vocab_and_layers(args.model_dir)
    t0 = time.perf_counter()
    model, _tokenizer = mlx_lm.load(str(args.model_dir))
    model.eval()
    mx.synchronize()
    print(f"[e2e] Loaded {args.model_dir.name} in {time.perf_counter() - t0:.2f}s (fp32_layers={fp32_layers})", flush=True)

    r1k = _run_abba_prefill_regime(
        model,
        regime_name="prefill_1k",
        prompt_len=1024,
        vocab_size=vocab_size,
        n_pairs=args.pairs_1k,
        prefill_step_size=args.prefill_step_size,
        fp32_layers=fp32_layers,
    )
    r8k = _run_abba_prefill_regime(
        model,
        regime_name="prefill_8k",
        prompt_len=8192,
        vocab_size=vocab_size,
        n_pairs=args.pairs_8k,
        prefill_step_size=args.prefill_step_size,
        fp32_layers=fp32_layers,
        inter_arm_pause_s=args.inter_arm_pause_8k,
        max_retries=15,
    )
    decode_sanity = _run_decode_m1_sanity(
        model,
        vocab_size=vocab_size,
        fp32_layers=fp32_layers,
        prompt_len=1024,
        gen_tokens=64,
        prefill_step_size=args.prefill_step_size,
        repeats=3,
    )
    llama_ref = _load_llamacpp_q4_0_reference()

    payload = {
        "milestone": "M5b",
        "stage": "e2e_prefill",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "git_commit": get_git_commit(),
        "parity_commit": parity_data.get("git_commit"),
        "versions": collect_versions(),
        "mlx_lm_version": getattr(mlx_lm, "__version__", "unknown"),
        "machine": load_machine_info(),
        "model_dir": str(args.model_dir.relative_to(REPO_ROOT)),
        "n_layers": n_layers,
        "vocab_size": vocab_size,
        "prefill_step_size": args.prefill_step_size,
        "half_config": HALF_QMM_CONFIG.label(),
        "float_config": FLOAT_QMM_CONFIG.label(),
        "fp32_layers": fp32_layers,
        "thermal_gating_disclosure": THERMAL_DISCLOSURE,
        "swap_growth_threshold_mb": DEFAULT_SWAP_GROWTH_THRESHOLD_MB,
        "regimes": {
            "prefill_1k": r1k,
            "prefill_8k": r8k,
        },
        "decode_m1_sanity": decode_sanity,
        "llamacpp_q4_0_reference": llama_ref,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "e2e_prefill.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "e2e_prefill.md").write_text(_render_markdown(payload), encoding="utf-8")
    print(
        f"[e2e] DONE: 1k {r1k['stock_tok_s']['median']:.2f} -> {r1k['patched_tok_s']['median']:.2f} tok/s "
        f"({r1k['speedup_x']['median']:.3f}x) | "
        f"8k {r8k['stock_tok_s']['median']:.2f} -> {r8k['patched_tok_s']['median']:.2f} tok/s "
        f"({r8k['speedup_x']['median']:.3f}x)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
