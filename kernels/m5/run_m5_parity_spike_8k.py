"""M5 Diagnostic Investigation: Root cause of the 8k step-45 logit spike.

Reuses `kernels/m5/run_m5_parity_steps.py` (same harness, same 4 prompts, same
runtime monkeypatch, and same 24 fp32-staged `linear_attn.in_proj_b` layers) to run:
  - Phase A: Full A/A baseline (stock prefill + stock decode, run twice) across all 4
    prompts (`short`, `1k`, `8k`, `natural`) x 64 steps.
  - Phase B: 3x repeated patched prefill + stock decode runs on the 8k synthetic
    prompt (through step 49, covering step 45 and neighbors 43..47) to test spike
    reproducibility, distribution flatness/entropy/margins, and worst-diff vocab index.
  - Phase C: Post-prefill KV cache and GatedDeltaNet recurrent/conv state comparison
    right after 8k prefill (patched vs stock, and stock vs stock when within budget),
    strictly excluding unused KVCache capacity beyond `cache.offset`.

Checkpoints raw summary JSON to `results/m5/parity_spike_8k.json` after every run and
appends Section 5 to `results/m5/parity.md` while keeping all existing bytes identical.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

_REPO_ROOT_STR = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, _REPO_ROOT_STR)

import mlx.core as mx
import mlx_lm
import numpy as np

from harness.bench import collect_versions, get_git_commit
from harness.memory import DEFAULT_SWAP_GROWTH_THRESHOLD_MB, swap_grew
from harness.thermal import THERMAL_DISCLOSURE
from kernels.m5.mlx_lm_patch import (
    DEFAULT_FP32_LAYERS,
    FLOAT_QMM_CONFIG,
    HALF_QMM_CONFIG,
    get_patch_stats,
    patched_mlx_lm,
    reset_patch_stats,
)
from kernels.m5.parity_spike_metrics import (
    CACHE_REL_DIFF_DEFINITION,
    DETAIL_STEPS,
    ENTROPY_DEFINITION,
    SPIKE_STEP,
    compare_logit_pair_detailed,
    compare_prefill_caches,
    compare_tensor_pair_f64,
    extract_active_cache_tensors,
    softmax_distribution_stats,
)
from kernels.m5.parity_spike_report import (
    SECTION_5_MARKER,
    build_diagnosis_summary,
    render_section_5_markdown,
)
from kernels.m5.prompts import (
    DEFAULT_MODEL_DIR,
    REPO_ROOT,
    build_parity_prompts,
    prefill_prompt_chunked,
)
from kernels.m5.run_m5_parity_steps import (
    NATURAL_PROMPT_END_LINE,
    NATURAL_PROMPT_FILE,
    NATURAL_PROMPT_SHA256,
    NATURAL_PROMPT_START_LINE,
    NATURAL_PROMPT_TEXT,
    PARITY_MD_PATH,
    PARITY_STEPS_JSON_PATH,
    RESULTS_DIR,
    _probe_raw_telemetry,
    _public_telemetry,
    append_parity_markdown,
    verify_natural_prompt_source,
)

PARITY_SPIKE_JSON_PATH = RESULTS_DIR / "parity_spike_8k.json"


def _wait_for_nominal_thermal(
    *, max_wait_s: float = 30.0, poll_interval_s: float = 5.0
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Probe telemetry; if thermal_state != nominal, wait briefly for nominal and record events."""
    events: list[dict[str, Any]] = []
    snap = _probe_raw_telemetry()
    if snap["thermal_state"] == "nominal":
        return snap, events

    start = time.monotonic()
    events.append(
        {
            "event": "thermal_non_nominal_detected",
            "thermal_state": snap["thermal_state"],
            "timestamp_utc": snap["thermal_timestamp_utc"],
        }
    )
    while snap["thermal_state"] != "nominal" and (time.monotonic() - start) < max_wait_s:
        time.sleep(min(poll_interval_s, max(0.1, max_wait_s - (time.monotonic() - start))))
        snap = _probe_raw_telemetry()
        events.append(
            {
                "event": "thermal_poll",
                "thermal_state": snap["thermal_state"],
                "elapsed_s": round(time.monotonic() - start, 2),
                "timestamp_utc": snap["thermal_timestamp_utc"],
            }
        )
    return snap, events


def _run_greedy_steps_low_mem(
    model: Any,
    prompt_ids: mx.array,
    *,
    gen_tokens: int = 64,
    prefill_step_size: int = 512,
    record_decode_routing: bool = False,
) -> dict[str, Any]:
    """Run greedy decoding for `gen_tokens` steps, freeing caches aggressively."""
    gc.collect()
    mx.clear_cache()
    t0 = time.perf_counter()
    cache = model.make_cache()
    logits = prefill_prompt_chunked(model, prompt_ids, cache, prefill_step_size=prefill_step_size)
    first_logits_f32 = logits[:, -1, :].astype(mx.float32)
    mx.eval(first_logits_f32)
    first_logits_np = np.asarray(first_logits_f32, dtype=np.float32).reshape(-1).copy()
    prefill_s = time.perf_counter() - t0
    prefill_stats = get_patch_stats() if record_decode_routing else None

    if record_decode_routing:
        reset_patch_stats()

    tok0 = int(np.argmax(first_logits_np))
    generated: list[int] = [tok0]
    step_logits_list: list[np.ndarray] = [first_logits_np]
    cur_tok = mx.array([[tok0]], dtype=mx.int32)

    t_dec0 = time.perf_counter()
    for _ in range(gen_tokens - 1):
        step_logits = model(cur_tok, cache=cache)
        step_logits_f32 = step_logits[:, -1, :].astype(mx.float32)
        next_y = mx.argmax(step_logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(step_logits_f32, next_y)
        logits_np = np.asarray(step_logits_f32, dtype=np.float32).reshape(-1).copy()
        tid = int(next_y.item())
        if tid != int(np.argmax(logits_np)):
            raise RuntimeError(f"Argmax mismatch between mx.argmax ({tid}) and np.argmax")
        generated.append(tid)
        step_logits_list.append(logits_np)
        cur_tok = next_y
    decode_s = time.perf_counter() - t_dec0

    decode_stats = get_patch_stats() if record_decode_routing else None
    del cache, logits, first_logits_f32, cur_tok
    gc.collect()
    mx.clear_cache()
    return {
        "tokens": generated,
        "step_logits": step_logits_list,
        "prefill_seconds": round(prefill_s, 3),
        "decode_seconds": round(decode_s, 3),
        "prefill_patch_stats": prefill_stats,
        "decode_patch_stats": decode_stats,
    }


def _parse_local_deadline(hhmm: str | None) -> float | None:
    if not hhmm:
        return None
    parts = hhmm.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM for --deadline-local, got {hhmm!r}")
    now = datetime.now().astimezone()
    return now.replace(hour=int(parts[0]), minute=int(parts[1]), second=0, microsecond=0).timestamp()


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _check_guards(
    *,
    initial_swap_mb: float,
    max_swap_growth_mb: float,
    deadline_epoch: float | None,
    phase_label: str,
    telemetry_log: list[dict[str, Any]],
) -> tuple[bool, str | None, dict[str, Any]]:
    snap, wait_events = _wait_for_nominal_thermal()
    swap_delta = float(snap["swap_used_mb"] - initial_swap_mb)
    telemetry_log.append(
        {
            "phase": phase_label,
            "swap_delta_from_start_mb": round(swap_delta, 2),
            "swap_growth_gt_64mb": bool(swap_delta > DEFAULT_SWAP_GROWTH_THRESHOLD_MB),
            "thermal_wait_events": wait_events,
            **_public_telemetry(snap),
        }
    )
    if swap_delta > max_swap_growth_mb:
        return True, f"Swap growth +{swap_delta:.2f} MB exceeded limit +{max_swap_growth_mb:.1f} MB at {phase_label}", snap
    if deadline_epoch is not None and time.time() >= deadline_epoch:
        now_str = datetime.now().astimezone().strftime("%H:%M:%S %z")
        return True, f"Wall-clock deadline reached ({now_str}) before {phase_label}", snap
    return False, None, snap


def _resolve_fp32_layers(fp32_layers_arg: str) -> list[str]:
    if fp32_layers_arg.strip().lower() == "none":
        return []
    if fp32_layers_arg.strip() and fp32_layers_arg.strip().lower() != "auto":
        return [s.strip() for s in fp32_layers_arg.split(",") if s.strip()]
    audit_layers: list[str] = []
    audit_path = RESULTS_DIR / "activation_range.json"
    if audit_path.exists():
        audit_layers = list(
            json.loads(audit_path.read_text(encoding="utf-8"))["audit"]["recommended_fp32_layers"]
        )
    return sorted(set(DEFAULT_FP32_LAYERS) | set(audit_layers))


def _summarize_aa_prompt(
    pname: str,
    pinfo: dict[str, Any],
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    tokenizer: Any,
    sec4_data: dict[str, Any],
    aa_gen_tokens: int,
) -> dict[str, Any]:
    toks_a, toks_b = res_a["tokens"], res_b["tokens"]
    logits_a, logits_b = res_a["step_logits"], res_b["step_logits"]
    step_records: list[dict[str, Any]] = []
    detail_records: list[dict[str, Any]] = []
    for t in range(aa_gen_tokens):
        is_detail = pname == "8k" and (t in DETAIL_STEPS)
        rec = compare_logit_pair_detailed(
            t,
            logits_a[t],
            logits_b[t],
            ref_input_token=None if t == 0 else toks_a[t - 1],
            cand_input_token=None if t == 0 else toks_b[t - 1],
            tokenizer=tokenizer if is_detail else None,
            include_distribution_stats=is_detail,
        )
        if is_detail:
            detail_records.append(rec)
        step_records.append(
            {
                "step": rec["step"],
                "bit_identical": rec["bit_identical"],
                "max_abs_diff": rec["max_abs_diff"],
                "mean_abs_diff": rec["mean_abs_diff"],
                "cosine_similarity": rec["cosine_similarity"],
                "centered_cosine_similarity": rec["centered_cosine_similarity"],
                "max_abs_vocab_idx": rec["max_abs_vocab_idx"],
                "top1_match": rec["top1_match"],
                "stock_a_top1": rec["stock_top1"],
                "stock_b_top1": rec["patched_top1"],
                "stock_a_margin": rec["stock_margin"],
                "stock_b_margin": rec["patched_margin"],
            }
        )

    worst_rec = max(step_records, key=lambda r: (r["max_abs_diff"], -r["step"]))
    min_cos_rec = min(step_records, key=lambda r: (r["cosine_similarity"], r["step"]))
    non_bit_steps = [r["step"] for r in step_records if not r["bit_identical"]]
    sec4_prompt = sec4_data.get("prompts", {}).get(pname)
    sec4_ref = (
        {
            "worst_max_abs_diff": sec4_prompt["worst_max_abs_diff"],
            "worst_max_abs_step": sec4_prompt["worst_max_abs_step"],
            "min_cosine_similarity": sec4_prompt["min_cosine_similarity"],
            "min_cosine_step": sec4_prompt["min_cosine_step"],
        }
        if sec4_prompt
        else None
    )
    return {
        "prompt_len": pinfo["length"],
        "gen_tokens": aa_gen_tokens,
        "bit_identical_all_steps": all(r["bit_identical"] for r in step_records) and (toks_a == toks_b),
        "non_bit_identical_step_count": len(non_bit_steps),
        "non_bit_identical_steps": non_bit_steps,
        "tokens_identical": toks_a == toks_b,
        "matching_tokens": sum(1 for a, b in zip(toks_a, toks_b) if a == b),
        "first_divergence_step": next((i for i, (a, b) in enumerate(zip(toks_a, toks_b)) if a != b), None),
        "worst_max_abs_diff": worst_rec["max_abs_diff"],
        "worst_max_abs_step": worst_rec["step"],
        "min_cosine_similarity": min_cos_rec["cosine_similarity"],
        "min_cosine_step": min_cos_rec["step"],
        "run_a_prefill_seconds": res_a["prefill_seconds"],
        "run_a_decode_seconds": res_a["decode_seconds"],
        "run_b_prefill_seconds": res_b["prefill_seconds"],
        "run_b_decode_seconds": res_b["decode_seconds"],
        "stock_a_tokens": toks_a,
        "stock_b_tokens": toks_b,
        "stock_a_matches_section4_tokens": (toks_a == sec4_prompt.get("stock_tokens")) if sec4_prompt else None,
        "stock_b_matches_section4_tokens": (toks_b == sec4_prompt.get("stock_tokens")) if sec4_prompt else None,
        "section4_patched_vs_stock": sec4_ref,
        "detail_steps": detail_records,
        "steps": step_records,
    }


def _summarize_patched_8k_run(
    run_idx: int,
    pres: dict[str, Any],
    stock_a_logits: list[np.ndarray],
    stock_a_tokens: list[int],
    stock_b_detail_logits: dict[int, np.ndarray],
    patched_run1_logits: list[np.ndarray] | None,
    tokenizer: Any,
) -> dict[str, Any]:
    ptoks, plogits = pres["tokens"], pres["step_logits"]
    n_cmp = min(len(plogits), len(stock_a_logits))
    steps_summary: list[dict[str, Any]] = []
    detail_records: list[dict[str, Any]] = []
    detail_vs_stock_b: list[dict[str, Any]] = []
    step_45_rec: dict[str, Any] | None = None

    for t in range(n_cmp):
        is_detail = t in DETAIL_STEPS
        rec = compare_logit_pair_detailed(
            t,
            stock_a_logits[t],
            plogits[t],
            ref_input_token=None if t == 0 else stock_a_tokens[t - 1],
            cand_input_token=None if t == 0 else ptoks[t - 1],
            tokenizer=tokenizer if is_detail else None,
            top_k_diffs=5,
            include_distribution_stats=is_detail,
        )
        if is_detail:
            detail_records.append(rec)
            if t == SPIKE_STEP:
                step_45_rec = rec
            if t in stock_b_detail_logits:
                rec_b = compare_logit_pair_detailed(
                    t,
                    stock_b_detail_logits[t],
                    plogits[t],
                    ref_input_token=None if t == 0 else stock_a_tokens[t - 1],
                    cand_input_token=None if t == 0 else ptoks[t - 1],
                    tokenizer=None,
                    include_distribution_stats=False,
                )
                detail_vs_stock_b.append(
                    {
                        "step": t,
                        "max_abs_diff": rec_b["max_abs_diff"],
                        "mean_abs_diff": rec_b["mean_abs_diff"],
                        "cosine_similarity": rec_b["cosine_similarity"],
                        "max_abs_vocab_idx": rec_b["max_abs_vocab_idx"],
                    }
                )
        steps_summary.append(
            {
                "step": rec["step"],
                "max_abs_diff": rec["max_abs_diff"],
                "mean_abs_diff": rec["mean_abs_diff"],
                "cosine_similarity": rec["cosine_similarity"],
                "centered_cosine_similarity": rec["centered_cosine_similarity"],
                "max_abs_vocab_idx": rec["max_abs_vocab_idx"],
                "top1_match": rec["top1_match"],
                "stock_top1": rec["stock_top1"],
                "patched_top1": rec["patched_top1"],
                "stock_margin": rec["stock_margin"],
                "patched_margin": rec["patched_margin"],
            }
        )

    vs_run1 = None
    if patched_run1_logits is not None:
        pvp_maxes: list[float] = []
        pvp_bits: list[bool] = []
        for a32, b32 in zip(patched_run1_logits, plogits):
            pvp_bits.append(bool(np.array_equal(a32, b32)))
            pvp_maxes.append(float(np.max(np.abs(b32.astype(np.float64) - a32.astype(np.float64)))))
        vs_run1 = {
            "all_steps_bit_identical": all(pvp_bits),
            "step_45_bit_identical": pvp_bits[SPIKE_STEP] if len(pvp_bits) > SPIKE_STEP else None,
            "step_45_max_abs_diff": pvp_maxes[SPIKE_STEP] if len(pvp_maxes) > SPIKE_STEP else None,
            "worst_max_abs_diff": max(pvp_maxes) if pvp_maxes else 0.0,
            "worst_max_abs_step": int(np.argmax(pvp_maxes)) if pvp_maxes else None,
        }

    dc = pres["decode_patch_stats"]
    worst_rec = max(steps_summary, key=lambda r: (r["max_abs_diff"], -r["step"]))
    min_cos_rec = min(steps_summary, key=lambda r: (r["cosine_similarity"], r["step"]))
    return {
        "run_index": run_idx,
        "gen_tokens": n_cmp,
        "exact_token_match_vs_stock_a": ptoks[:n_cmp] == stock_a_tokens[:n_cmp],
        "matching_tokens_vs_stock_a": sum(1 for a, b in zip(stock_a_tokens[:n_cmp], ptoks[:n_cmp]) if a == b),
        "worst_max_abs_diff": worst_rec["max_abs_diff"],
        "worst_max_abs_step": worst_rec["step"],
        "min_cosine_similarity": min_cos_rec["cosine_similarity"],
        "min_cosine_step": min_cos_rec["step"],
        "step_45": step_45_rec,
        "detail_steps": detail_records,
        "detail_steps_vs_stock_b": detail_vs_stock_b,
        "vs_patched_run_1": vs_run1,
        "prefill_seconds": pres["prefill_seconds"],
        "decode_seconds": pres["decode_seconds"],
        "prefill_patch_stats": pres["prefill_patch_stats"],
        "decode_patch_stats": dc,
        "decode_m1_100pct_stock": (
            dc["patched_calls_half"] == 0 and dc["patched_calls_float"] == 0 and dc["stock_m1_calls"] > 0
        ),
        "tokens": ptoks,
        "steps": steps_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Investigate the 8k step-45 logit spike (A/A baseline, 3x patched reproducibility, entropy/margin, post-prefill cache diff)."
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--aa-gen-tokens", type=int, default=64)
    parser.add_argument("--patched-8k-gen-tokens", type=int, default=50)
    parser.add_argument("--patched-8k-repeats", type=int, default=3)
    parser.add_argument("--prefill-step-size", type=int, default=512)
    parser.add_argument("--fp32-layers", type=str, default="")
    parser.add_argument("--max-swap-growth-mb", type=float, default=2048.0)
    parser.add_argument("--deadline-local", type=str, default="15:46")
    parser.add_argument("--json-out", type=Path, default=PARITY_SPIKE_JSON_PATH)
    parser.add_argument("--parity-md", type=Path, default=PARITY_MD_PATH)
    parser.add_argument("--no-append-md", action="store_true")
    parser.add_argument("--render-only", action="store_true", help="Re-render Section 5 from existing JSON without running inference.")
    args = parser.parse_args()

    if args.render_only:
        payload = json.loads(args.json_out.read_text(encoding="utf-8"))
        payload["diagnosis_summary"] = build_diagnosis_summary(payload)
        _save_checkpoint(args.json_out, payload)
        if not args.no_append_md:
            append_parity_markdown(args.parity_md, render_section_5_markdown(payload), section_marker=SECTION_5_MARKER)
            print(f"[spike-8k] Re-rendered Section 5 to {args.parity_md} from {args.json_out}", flush=True)
        return 0

    fp32_layers = _resolve_fp32_layers(args.fp32_layers)
    deadline_epoch = _parse_local_deadline(args.deadline_local) if args.deadline_local else None
    natural_meta = verify_natural_prompt_source(REPO_ROOT)
    sec4_data = json.loads(PARITY_STEPS_JSON_PATH.read_text(encoding="utf-8")) if PARITY_STEPS_JSON_PATH.exists() else {}

    telemetry_log: list[dict[str, Any]] = []
    init_snap, init_wait = _wait_for_nominal_thermal()
    initial_swap_mb = float(init_snap["swap_used_mb"])
    telemetry_log.append(
        {
            "phase": "initial_before_model_load",
            "swap_delta_from_start_mb": 0.0,
            "swap_growth_gt_64mb": False,
            "thermal_wait_events": init_wait,
            **_public_telemetry(init_snap),
        }
    )

    steps_8k_s4 = sec4_data.get("prompts", {}).get("8k", {}).get("steps", [])
    payload: dict[str, Any] = {
        "milestone": "M5c",
        "stage": "parity_spike_8k_diagnosis",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "updated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "git_commit": get_git_commit(),
        "versions": collect_versions(),
        "mlx_lm_version": getattr(mlx_lm, "__version__", "unknown"),
        "model_dir": str(args.model_dir.relative_to(REPO_ROOT)),
        "aa_gen_tokens": args.aa_gen_tokens,
        "patched_8k_gen_tokens": args.patched_8k_gen_tokens,
        "patched_8k_repeats": args.patched_8k_repeats,
        "prefill_step_size": args.prefill_step_size,
        "detail_steps": list(DETAIL_STEPS),
        "spike_step": SPIKE_STEP,
        "half_config": HALF_QMM_CONFIG.label(),
        "float_config": FLOAT_QMM_CONFIG.label(),
        "fp32_layers": sorted(fp32_layers),
        "entropy_definition": ENTROPY_DEFINITION,
        "cache_rel_diff_definition": CACHE_REL_DIFF_DEFINITION,
        "thermal_gating_disclosure": THERMAL_DISCLOSURE,
        "swap_growth_threshold_mb": DEFAULT_SWAP_GROWTH_THRESHOLD_MB,
        "max_swap_growth_limit_mb": args.max_swap_growth_mb,
        "stopped_early": False,
        "stop_reason": None,
        "section4_8k_step45": steps_8k_s4[SPIKE_STEP] if len(steps_8k_s4) > SPIKE_STEP else None,
        "telemetry_checkpoints": telemetry_log,
        "aa_baseline": {},
        "patched_8k_runs": [],
        "prefill_cache_comparison": None,
    }
    _save_checkpoint(args.json_out, payload)

    t0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(str(args.model_dir))
    model.eval()
    mx.synchronize()
    print(f"[spike-8k] Loaded {args.model_dir.name} in {time.perf_counter() - t0:.2f}s (fp32_layers={len(fp32_layers)})", flush=True)

    prompts = build_parity_prompts(tokenizer, args.model_dir)
    nat_ids = list(tokenizer.encode(NATURAL_PROMPT_TEXT))
    prompts["natural"] = {
        "name": "natural",
        "tokens": mx.array([nat_ids], dtype=mx.int32),
        "length": len(nat_ids),
        "source": f"{NATURAL_PROMPT_FILE}:{NATURAL_PROMPT_START_LINE}-{NATURAL_PROMPT_END_LINE} (sha256={NATURAL_PROMPT_SHA256[:12]})",
        "first_8_tokens": nat_ids[:8],
        "natural_meta": natural_meta,
    }

    stop_now, stop_reason, _ = _check_guards(
        initial_swap_mb=initial_swap_mb,
        max_swap_growth_mb=args.max_swap_growth_mb,
        deadline_epoch=deadline_epoch,
        phase_label="after_model_load",
        telemetry_log=telemetry_log,
    )

    stock_a_8k_logits: list[np.ndarray] | None = None
    stock_b_8k_detail_logits: dict[int, np.ndarray] = {}
    stock_a_8k_tokens: list[int] | None = None

    # Phase A: Full A/A baseline (4 prompts x 64 steps, stock vs stock)
    if not stop_now:
        for pname in ("short", "1k", "8k", "natural"):
            stop_now, stop_reason, _ = _check_guards(
                initial_swap_mb=initial_swap_mb,
                max_swap_growth_mb=args.max_swap_growth_mb,
                deadline_epoch=deadline_epoch,
                phase_label=f"before_aa_{pname}",
                telemetry_log=telemetry_log,
            )
            if stop_now:
                break
            pinfo = prompts[pname]
            res_a = _run_greedy_steps_low_mem(model, pinfo["tokens"], gen_tokens=args.aa_gen_tokens, prefill_step_size=args.prefill_step_size)
            res_b = _run_greedy_steps_low_mem(model, pinfo["tokens"], gen_tokens=args.aa_gen_tokens, prefill_step_size=args.prefill_step_size)
            aa_entry = _summarize_aa_prompt(pname, pinfo, res_a, res_b, tokenizer, sec4_data, args.aa_gen_tokens)
            payload["aa_baseline"][pname] = aa_entry
            payload["updated_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            _save_checkpoint(args.json_out, payload)
            print(f"  [A/A {pname}] bit_identical={aa_entry['bit_identical_all_steps']} | worst_max_abs={aa_entry['worst_max_abs_diff']:.6f}", flush=True)

            if pname == "8k":
                keep_n = min(args.patched_8k_gen_tokens, len(res_a["step_logits"]))
                stock_a_8k_logits = res_a["step_logits"][:keep_n]
                stock_a_8k_tokens = res_a["tokens"][:keep_n]
                for s in DETAIL_STEPS:
                    if s < len(res_b["step_logits"]):
                        stock_b_8k_detail_logits[s] = res_b["step_logits"][s]
            del res_a, res_b
            gc.collect()
            mx.clear_cache()

    # Phase B: 3x Patched Prefill + Stock Decode on 8k
    patched_run1_logits: list[np.ndarray] | None = None
    if not stop_now and stock_a_8k_logits is not None and stock_a_8k_tokens is not None:
        p8k_tokens = prompts["8k"]["tokens"]
        for run_idx in range(1, args.patched_8k_repeats + 1):
            stop_now, stop_reason, _ = _check_guards(
                initial_swap_mb=initial_swap_mb,
                max_swap_growth_mb=args.max_swap_growth_mb,
                deadline_epoch=deadline_epoch,
                phase_label=f"before_patched_8k_run_{run_idx}",
                telemetry_log=telemetry_log,
            )
            if stop_now:
                break
            with patched_mlx_lm(model, fp32_layers=fp32_layers, track_stats=True):
                pres = _run_greedy_steps_low_mem(
                    model, p8k_tokens, gen_tokens=args.patched_8k_gen_tokens, prefill_step_size=args.prefill_step_size, record_decode_routing=True
                )
            run_entry = _summarize_patched_8k_run(
                run_idx, pres, stock_a_8k_logits, stock_a_8k_tokens, stock_b_8k_detail_logits, patched_run1_logits, tokenizer
            )
            if run_idx == 1:
                patched_run1_logits = pres["step_logits"]
            payload["patched_8k_runs"].append(run_entry)
            payload["updated_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            _save_checkpoint(args.json_out, payload)
            del pres
            gc.collect()
            mx.clear_cache()

    del stock_a_8k_logits, stock_b_8k_detail_logits, patched_run1_logits
    gc.collect()
    mx.clear_cache()

    # Phase C: Post-prefill KV cache / recurrent state comparison (8k)
    if not stop_now:
        stop_now, stop_reason, _ = _check_guards(
            initial_swap_mb=initial_swap_mb,
            max_swap_growth_mb=args.max_swap_growth_mb,
            deadline_epoch=deadline_epoch,
            phase_label="before_prefill_cache_comparison",
            telemetry_log=telemetry_log,
        )
    if not stop_now:
        p8k_tokens = prompts["8k"]["tokens"]
        t_c0 = time.perf_counter()
        stock_cache = model.make_cache()
        stock_l0 = prefill_prompt_chunked(model, p8k_tokens, stock_cache, prefill_step_size=args.prefill_step_size)
        mx.eval(stock_l0, [c.state for c in stock_cache])
        del stock_l0
        mx.clear_cache()

        with patched_mlx_lm(model, fp32_layers=fp32_layers, track_stats=True):
            patched_cache = model.make_cache()
            patched_l0 = prefill_prompt_chunked(model, p8k_tokens, patched_cache, prefill_step_size=args.prefill_step_size)
            mx.eval(patched_l0, [c.state for c in patched_cache])
            del patched_l0
            mx.clear_cache()

        pvs_cache_cmp = compare_prefill_caches(stock_cache, patched_cache)
        del patched_cache
        gc.collect()
        mx.clear_cache()

        stop_svs, _, _ = _check_guards(
            initial_swap_mb=initial_swap_mb,
            max_swap_growth_mb=args.max_swap_growth_mb,
            deadline_epoch=deadline_epoch,
            phase_label="before_stock_vs_stock_cache_comparison",
            telemetry_log=telemetry_log,
        )
        svs_cache_cmp = None
        if not stop_svs:
            stock_cache_2 = model.make_cache()
            stock_l0_2 = prefill_prompt_chunked(model, p8k_tokens, stock_cache_2, prefill_step_size=args.prefill_step_size)
            mx.eval(stock_l0_2, [c.state for c in stock_cache_2])
            del stock_l0_2
            mx.clear_cache()
            svs_cache_cmp = compare_prefill_caches(stock_cache, stock_cache_2)
            del stock_cache_2

        del stock_cache
        gc.collect()
        mx.clear_cache()

        payload["prefill_cache_comparison"] = {
            "prompt": "8k",
            "prompt_len": prompts["8k"]["length"],
            "elapsed_seconds": round(time.perf_counter() - t_c0, 3),
            "patched_vs_stock": pvs_cache_cmp,
            "stock_vs_stock": svs_cache_cmp,
        }
        payload["updated_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        _save_checkpoint(args.json_out, payload)

    if stop_now:
        payload["stopped_early"] = True
        payload["stop_reason"] = stop_reason

    final_snap, final_wait = _wait_for_nominal_thermal(max_wait_s=5.0, poll_interval_s=2.0)
    final_swap_delta = float(final_snap["swap_used_mb"] - initial_swap_mb)
    telemetry_log.append(
        {
            "phase": "final_complete",
            "swap_delta_from_start_mb": round(final_swap_delta, 2),
            "swap_growth_gt_64mb": bool(final_swap_delta > DEFAULT_SWAP_GROWTH_THRESHOLD_MB),
            "thermal_wait_events": final_wait,
            **_public_telemetry(final_snap),
        }
    )
    payload["final_swap_delta_mb"] = round(final_swap_delta, 2)
    payload["peak_swap_delta_mb"] = round(max((c["swap_delta_from_start_mb"] for c in telemetry_log), default=0.0), 2)
    payload["swap_growth_flagged"] = bool(
        swap_grew(init_snap["_mem_snapshot"], final_snap["_mem_snapshot"], DEFAULT_SWAP_GROWTH_THRESHOLD_MB)
        or payload["peak_swap_delta_mb"] > DEFAULT_SWAP_GROWTH_THRESHOLD_MB
    )
    payload["diagnosis_summary"] = build_diagnosis_summary(payload)
    payload["updated_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    _save_checkpoint(args.json_out, payload)

    if not args.no_append_md:
        append_parity_markdown(args.parity_md, render_section_5_markdown(payload), section_marker=SECTION_5_MARKER)
        print(f"[spike-8k] Appended Section 5 to {args.parity_md}", flush=True)

    return 0


__all__ = [
    "CACHE_REL_DIFF_DEFINITION",
    "DETAIL_STEPS",
    "ENTROPY_DEFINITION",
    "PARITY_SPIKE_JSON_PATH",
    "SECTION_5_MARKER",
    "SPIKE_STEP",
    "build_diagnosis_summary",
    "compare_logit_pair_detailed",
    "compare_prefill_caches",
    "compare_tensor_pair_f64",
    "extract_active_cache_tensors",
    "render_section_5_markdown",
    "softmax_distribution_stats",
]

if __name__ == "__main__":
    raise SystemExit(main())
