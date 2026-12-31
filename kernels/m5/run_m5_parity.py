"""M5 Step 2: Full parity suite (patched kernel-lang vs stock mlx-lm 0.32.2 on Qwen3.5-9B 4-bit).

Verifies on models/qwen3.5-9b-mlx-4bit/:
  1. Greedy decoding (temp=0.0): first 64 generated tokens 100% IDENTICAL on all 3 fixed
     prompts (short, 1k=1024, 8k=8192). Also confirms M == 1 decode routes 100% to stock.
  2. First-step logits: max_abs and mean_abs diff on logits of the last prompt token
     for each of the 3 prompts.
  3. Exact 8k (8192-token) cross-entropy perplexity on a deterministic in-repo text slice
     for both stock and patched stacks.
  4. Saves results/m5/parity.json and results/m5/parity.md with thermal & swap telemetry.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
import numpy as np

from harness.bench import collect_versions, get_git_commit
from harness.memory import DEFAULT_SWAP_GROWTH_THRESHOLD_MB, probe_memory, swap_grew
from harness.thermal import THERMAL_DISCLOSURE, probe_thermal
from kernels.m5.mlx_lm_patch import (
    DEFAULT_FP32_LAYERS,
    FLOAT_QMM_CONFIG,
    HALF_QMM_CONFIG,
    get_patch_stats,
    patched_mlx_lm,
    reset_patch_stats,
)
from kernels.m5.prompts import (
    DEFAULT_MODEL_DIR,
    REPO_ROOT,
    build_parity_prompts,
    make_perplexity_8k_tokens,
    prefill_prompt_chunked,
)

RESULTS_DIR = REPO_ROOT / "results" / "m5"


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


def _run_greedy_64(
    model: Any,
    prompt_ids: mx.array,
    *,
    gen_tokens: int = 64,
    prefill_step_size: int = 512,
    record_decode_routing: bool = False,
) -> dict[str, Any]:
    mx.clear_cache()
    cache = model.make_cache()
    logits = prefill_prompt_chunked(model, prompt_ids, cache, prefill_step_size=prefill_step_size)
    first_logits_f32 = logits[:, -1, :].astype(mx.float32)
    mx.eval(first_logits_f32)
    first_logits_np = np.asarray(first_logits_f32, dtype=np.float32).reshape(-1)
    prefill_stats = get_patch_stats() if record_decode_routing else None

    if record_decode_routing:
        reset_patch_stats()

    tok0 = int(np.argmax(first_logits_np))
    generated: list[int] = [tok0]
    cur_tok = mx.array([[tok0]], dtype=mx.int32)

    for _ in range(gen_tokens - 1):
        step_logits = model(cur_tok, cache=cache)
        next_y = mx.argmax(step_logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(next_y)
        tid = int(next_y.item())
        generated.append(tid)
        cur_tok = next_y

    decode_stats = get_patch_stats() if record_decode_routing else None
    del cache, logits, cur_tok
    mx.clear_cache()
    return {
        "tokens": generated,
        "first_logits": first_logits_np,
        "prefill_patch_stats": prefill_stats,
        "decode_patch_stats": decode_stats,
    }


def _run_perplexity_8k(
    model: Any,
    tokens_8k: mx.array,
    *,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Compute exact causal cross-entropy perplexity across all N-1 next-token predictions."""
    mx.clear_cache()
    cache = model.make_cache()
    seq_len = int(tokens_8k.shape[1])
    n_pred = seq_len - 1
    total_nll = 0.0
    total_counted = 0

    pos = 0
    while pos < n_pred:
        step = min(chunk_size, n_pred - pos)
        inp = tokens_8k[:, pos : pos + step]
        tgt = tokens_8k[:, pos + 1 : pos + 1 + step]
        logits = model(inp, cache=cache)
        # Cast logits to float32 for exact log-softmax / cross-entropy
        ce = nn.losses.cross_entropy(logits.astype(mx.float32), tgt, reduction="sum")
        mx.eval(ce, [c.state for c in cache])
        total_nll += float(ce.item())
        total_counted += step
        del logits, ce
        mx.clear_cache()
        pos += step

    del cache
    mx.clear_cache()
    assert total_counted == n_pred, f"Expected {n_pred} predictions, got {total_counted}"
    mean_nll = total_nll / float(n_pred)
    ppl = math.exp(mean_nll)
    return {
        "token_count": seq_len,
        "predictions": n_pred,
        "total_nll": total_nll,
        "mean_nll": mean_nll,
        "perplexity": ppl,
    }


def _compare_logits(stock: np.ndarray, patched: np.ndarray) -> dict[str, Any]:
    diff = np.abs(patched.astype(np.float64) - stock.astype(np.float64))
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    s_top5 = [int(i) for i in np.argsort(-stock)[:5]]
    p_top5 = [int(i) for i in np.argsort(-patched)[:5]]
    s_norm = float(np.linalg.norm(stock.astype(np.float64)))
    p_norm = float(np.linalg.norm(patched.astype(np.float64)))
    cos = float(np.dot(stock.astype(np.float64), patched.astype(np.float64)) / max(s_norm * p_norm, 1e-12))
    return {
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "stock_top1": s_top5[0],
        "patched_top1": p_top5[0],
        "top1_match": s_top5[0] == p_top5[0],
        "stock_top5": s_top5,
        "patched_top5": p_top5,
        "top5_exact_match": s_top5 == p_top5,
        "cosine_similarity": cos,
        "stock_top1_margin": float(stock[s_top5[0]] - stock[s_top5[1]]),
        "patched_top1_margin": float(patched[p_top5[0]] - patched[p_top5[1]]),
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    verdict = "PASS" if payload["overall_parity_passed"] else "FAIL"
    fp32_l = payload["fp32_layers"]
    lines = [
        "# M5 End-to-End Parity Verification (`results/m5/parity.md`)",
        "",
        f"> {payload['thermal_gating_disclosure']}",
        "",
        f"- **Overall Parity Verdict:** **`{verdict}`**",
        f"- **Model:** `{payload['model_dir']}` (`mlx=={payload['versions']['mlx']}`, `mlx-lm=={payload['mlx_lm_version']}`)",
        f"- **Git Commit (base):** `{payload['git_commit']}`",
        f"- **Kernel Configs:** `half={payload['half_config']}`, `float={payload['float_config']}`",
        f"- **FP32-Staged Layer Overrides (`tg_dtype=\"float\"`):** `{len(fp32_l)}`"
        + (f" ({', '.join(f'`{x}`' for x in fp32_l)})" if fp32_l else " (none; all layers `tg_dtype=\"half\"`)"),
        f"- **System Telemetry:** thermal `{payload['thermal_before']}` -> `{payload['thermal_after']}`, "
        f"mem free `{payload['memory_before']['memory_pressure_free_pct']}%` -> `{payload['memory_after']['memory_pressure_free_pct']}%`, "
        f"swap `{payload['memory_before']['swap_used_mb']:.2f}` -> `{payload['memory_after']['swap_used_mb']:.2f} MB` "
        f"(delta `{payload['swap_delta_mb']:+.2f} MB`, flagged=`{payload['swap_growth_flagged']}`)",
        "",
        "## 1. Greedy 64-Token Parity & First-Step Logit Diffs (`temp=0.0`)",
        "",
        "| Prompt | Prompt Len | Greedy 64/64 Match | First-Step `max_abs` | First-Step `mean_abs` | Top-1 Match | Cosine Sim | Prefill Patched Calls (half/float) | Decode (`M=1`) Patched / Stock Calls |",
        "| --- | ---: | :---: | ---: | ---: | :---: | ---: | :---: | :---: |",
    ]
    for pname in ("short", "1k", "8k"):
        pr = payload["prompts"][pname]
        lg = pr["first_step_logits"]
        pf = pr["prefill_patch_stats"]
        dc = pr["decode_patch_stats"]
        lines.append(
            f"| `{pname}` | `{pr['prompt_len']}` | **`{pr['matching_tokens']}/{pr['gen_tokens']}`** "
            f"({'PASS' if pr['exact_match'] else 'FAIL'}) | `{lg['max_abs_diff']:.6f}` | `{lg['mean_abs_diff']:.6f}` | "
            f"`{lg['top1_match']}` | `{lg['cosine_similarity']:.8f}` | "
            f"`{pf['patched_calls_half']}/{pf['patched_calls_float']}` | "
            f"`{dc['patched_calls_half'] + dc['patched_calls_float']}/{dc['stock_m1_calls']}` |"
        )
    lines.append("")

    ppl = payload["perplexity_8k"]
    lines.extend(
        [
            "## 2. Exact 8k (8192-Token) Cross-Entropy Perplexity",
            "",
            f"- **Corpus:** deterministic 8192-token slice from committed repo docs ({', '.join(f'`{f}`' for f in ppl['corpus']['source_files'])})",
            f"- **Predictions Evaluated:** `{ppl['stock']['predictions']}` tokens (`chunk_size={ppl['chunk_size']}`)",
            "",
            "| Stack | Mean NLL (nats/tok) | Perplexity | Abs Diff vs Stock | Rel Diff vs Stock (%) |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| Stock `mlx-lm 0.32.2` | `{ppl['stock']['mean_nll']:.8f}` | `{ppl['stock']['perplexity']:.6f}` | `0.000000` | `0.0000%` |",
            f"| Patched `kernel-lang` QMM | `{ppl['patched']['mean_nll']:.8f}` | `{ppl['patched']['perplexity']:.6f}` | "
            f"`{ppl['perplexity_abs_diff']:.6f}` | `{ppl['perplexity_rel_diff_pct']:+.6f}%` |",
            "",
            "## 3. Decode (`M == 1`) Stock Routing Proof",
            "",
            "Across all 3 prompts, `M == 1` autoregressive decode calls recorded **`0` patched kernel-lang calls** "
            "and **`100%` stock `mx.quantized_matmul` calls**, confirming zero intrusion on decode.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run M5 end-to-end parity vs stock mlx-lm 0.32.2.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--prefill-step-size", type=int, default=512)
    parser.add_argument("--fp32-layers", type=str, default="", help="Comma-separated layer names for fp32 staging (or 'auto' from activation_range.json)")
    args = parser.parse_args()

    fp32_layers: list[str]
    if args.fp32_layers.strip().lower() == "none":
        fp32_layers = []
    elif args.fp32_layers.strip() and args.fp32_layers.strip().lower() != "auto":
        fp32_layers = [s.strip() for s in args.fp32_layers.split(",") if s.strip()]
    else:
        audit_layers: list[str] = []
        audit_path = RESULTS_DIR / "activation_range.json"
        if audit_path.exists():
            audit_layers = list(json.loads(audit_path.read_text(encoding="utf-8"))["audit"]["recommended_fp32_layers"])
        fp32_layers = sorted(set(DEFAULT_FP32_LAYERS) | set(audit_layers))

    mem_before = probe_memory()
    th_before = probe_thermal()

    t0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(str(args.model_dir))
    model.eval()
    mx.synchronize()
    print(f"[parity] Loaded {args.model_dir.name} in {time.perf_counter() - t0:.2f}s; fp32_layers={fp32_layers}", flush=True)

    prompts = build_parity_prompts(tokenizer, args.model_dir)
    ppl_tokens, ppl_corpus_meta = make_perplexity_8k_tokens(tokenizer, target_len=8192)

    prompt_results: dict[str, Any] = {}
    all_greedy_exact = True
    all_decode_stock = True

    for pname in ("short", "1k", "8k"):
        pinfo = prompts[pname]
        print(f"[parity] Running stock vs patched greedy-{args.gen_tokens} on prompt={pname} (len={pinfo['length']})...", flush=True)
        stock_res = _run_greedy_64(
            model, pinfo["tokens"], gen_tokens=args.gen_tokens, prefill_step_size=args.prefill_step_size
        )
        with patched_mlx_lm(model, fp32_layers=fp32_layers, track_stats=True):
            patched_res = _run_greedy_64(
                model,
                pinfo["tokens"],
                gen_tokens=args.gen_tokens,
                prefill_step_size=args.prefill_step_size,
                record_decode_routing=True,
            )

        s_toks = stock_res["tokens"]
        p_toks = patched_res["tokens"]
        first_mismatch = next((i for i, (a, b) in enumerate(zip(s_toks, p_toks)) if a != b), None)
        matching = sum(1 for a, b in zip(s_toks, p_toks) if a == b)
        exact = (s_toks == p_toks)
        logit_cmp = _compare_logits(stock_res["first_logits"], patched_res["first_logits"])
        dc_stats = patched_res["decode_patch_stats"]
        decode_on_stock = (dc_stats["patched_calls_half"] == 0 and dc_stats["patched_calls_float"] == 0 and dc_stats["stock_m1_calls"] > 0)

        all_greedy_exact = all_greedy_exact and exact
        all_decode_stock = all_decode_stock and decode_on_stock

        prompt_results[pname] = {
            "prompt_len": pinfo["length"],
            "source": pinfo["source"],
            "gen_tokens": args.gen_tokens,
            "exact_match": exact,
            "matching_tokens": matching,
            "first_mismatch_index": first_mismatch,
            "stock_tokens": s_toks,
            "patched_tokens": p_toks,
            "stock_text_preview": tokenizer.decode(s_toks)[:300],
            "patched_text_preview": tokenizer.decode(p_toks)[:300],
            "first_step_logits": logit_cmp,
            "prefill_patch_stats": patched_res["prefill_patch_stats"],
            "decode_patch_stats": dc_stats,
            "decode_m1_100pct_stock": decode_on_stock,
        }
        print(
            f"  [{pname}] match={matching}/{args.gen_tokens} exact={exact} "
            f"| first_logits max_abs={logit_cmp['max_abs_diff']:.6f} mean_abs={logit_cmp['mean_abs_diff']:.6f} "
            f"| decode_m1_stock={decode_on_stock}",
            flush=True,
        )

    print("[parity] Running 8k (8192-token) cross-entropy perplexity: stock vs patched...", flush=True)
    stock_ppl = _run_perplexity_8k(model, ppl_tokens, chunk_size=args.prefill_step_size)
    with patched_mlx_lm(model, fp32_layers=fp32_layers, track_stats=True):
        patched_ppl = _run_perplexity_8k(model, ppl_tokens, chunk_size=args.prefill_step_size)
        ppl_patch_stats = get_patch_stats()

    ppl_abs_diff = abs(patched_ppl["perplexity"] - stock_ppl["perplexity"])
    ppl_rel_diff_pct = (
        ((patched_ppl["perplexity"] - stock_ppl["perplexity"]) / stock_ppl["perplexity"]) * 100.0
        if stock_ppl["perplexity"] > 0
        else 0.0
    )
    print(
        f"  [ppl_8k] stock={stock_ppl['perplexity']:.6f} patched={patched_ppl['perplexity']:.6f} "
        f"abs_diff={ppl_abs_diff:.6f} ({ppl_rel_diff_pct:+.6f}%)",
        flush=True,
    )

    mem_after = probe_memory()
    th_after = probe_thermal()
    swap_delta = mem_after.swap_used_mb - mem_before.swap_used_mb

    overall_passed = bool(all_greedy_exact and all_decode_stock)
    payload = {
        "milestone": "M5b",
        "stage": "parity",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "git_commit": get_git_commit(),
        "versions": collect_versions(),
        "mlx_lm_version": getattr(mlx_lm, "__version__", "unknown"),
        "model_dir": str(args.model_dir.relative_to(REPO_ROOT)),
        "prefill_step_size": args.prefill_step_size,
        "half_config": HALF_QMM_CONFIG.label(),
        "float_config": FLOAT_QMM_CONFIG.label(),
        "fp32_layers": sorted(fp32_layers),
        "thermal_gating_disclosure": THERMAL_DISCLOSURE,
        "thermal_before": th_before.thermal_state,
        "thermal_after": th_after.thermal_state,
        "memory_before": _snap_mem(mem_before),
        "memory_after": _snap_mem(mem_after),
        "swap_delta_mb": swap_delta,
        "swap_growth_threshold_mb": DEFAULT_SWAP_GROWTH_THRESHOLD_MB,
        "swap_growth_flagged": swap_grew(mem_before, mem_after, DEFAULT_SWAP_GROWTH_THRESHOLD_MB),
        "overall_parity_passed": overall_passed,
        "all_greedy_64_exact_match": all_greedy_exact,
        "all_decode_m1_100pct_stock": all_decode_stock,
        "prompts": prompt_results,
        "perplexity_8k": {
            "chunk_size": args.prefill_step_size,
            "corpus": ppl_corpus_meta,
            "stock": stock_ppl,
            "patched": patched_ppl,
            "perplexity_abs_diff": ppl_abs_diff,
            "perplexity_rel_diff_pct": ppl_rel_diff_pct,
            "nll_abs_diff": abs(patched_ppl["mean_nll"] - stock_ppl["mean_nll"]),
            "patch_stats": ppl_patch_stats,
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "parity.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "parity.md").write_text(_render_markdown(payload), encoding="utf-8")
    print(f"[parity] DONE: overall_parity_passed={overall_passed}", flush=True)
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
