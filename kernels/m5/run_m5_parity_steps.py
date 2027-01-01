"""M5 Parity Follow-Up: Per-step 64-token greedy decode logit diffs & natural-text prompt.

Records per-step logit diffs (patched kernel-lang vs stock mlx-lm 0.32.2) across all
64 greedy decode steps (step 0 from prefill + steps 1..63 from M=1 autoregressive decode)
on models/qwen3.5-9b-mlx-4bit/, using the exact same runtime monkeypatch and 24
fp32-staged `in_proj_b` layers as `kernels/m5/run_m5_parity.py`.

Outputs:
  - results/m5/parity_steps.json (new raw per-step JSON; does NOT modify parity.json)
  - Appends Section 4 to results/m5/parity.md while preserving every existing byte unchanged.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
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
    prefill_prompt_chunked,
)

RESULTS_DIR = REPO_ROOT / "results" / "m5"
PARITY_JSON_PATH = RESULTS_DIR / "parity.json"
PARITY_MD_PATH = RESULTS_DIR / "parity.md"
PARITY_STEPS_JSON_PATH = RESULTS_DIR / "parity_steps.json"

SECTION_MARKER = "## 4. Per-Step 64-Token Decode Logit Parity & Natural-Text Prompt Follow-Up"

# Fixed natural-text prompt taken verbatim from repo docs (lang/README.md, 1-based line 3-3).
# Stored verbatim with its SHA-256 so the prompt remains reproducible even if lang/README.md changes.
NATURAL_PROMPT_FILE = "lang/README.md"
NATURAL_PROMPT_START_LINE = 3
NATURAL_PROMPT_END_LINE = 3
NATURAL_PROMPT_TEXT = (
    "Implements M1–M5 against the frozen Contract `v0.2` (`lang/contract/v0.2.json`, "
    "ABI `mlx_metal_kernel`), including rank polymorphism (`[...]`, `[..., N]`, "
    "`numel(buf)`, `batch(buf)`), 1D/2D/3D double-buffered threadgroup `shared` "
    "memory/tiles, cooperative `for` loops, 2D blocked `simdgroup_matrix` (8x8 MMA) "
    "dense GEMM with FP32 accumulation, bitwise operators (`&`, `|`, `^`, `<<`, `>>`, "
    "`~`), unsigned integer types (`u32`, `u16`, `u8`), nibble unpack & affine dequant "
    "primitives (`unpack_u4`, `unpack_bits`, `dequant_affine`, `tile_dequant_q4`), "
    "4-bit affine quantized matmul (`kernels/m5/qmm_4bit_affine.x`), and autotuning."
)
NATURAL_PROMPT_SHA256 = "56023fede5680063bac11d7c22c237d760550e58e67d3352aa09c98e2c3234ea"

# IEEE-754-style bfloat16 constants: 1 sign, 8 exponent (bias 127, e_min=-126), 7 explicit mantissa bits.
BF16_MANTISSA_BITS = 7
BF16_MIN_NORMAL_EXP = -126
BF16_MIN_SUBNORMAL = math.ldexp(1.0, BF16_MIN_NORMAL_EXP - BF16_MANTISSA_BITS)  # 2^-133

BF16_ULP_FORMULA_DESCRIPTION = (
    "For finite logit x: let a = |x| (negative logits use magnitude |x| symmetrically, "
    "so ulp_bf16(-x) = ulp_bf16(x)). If a == 0 or a < 2^-126 (zero and bf16 subnormal range), "
    "ulp_bf16(x) = 2^-133 (~9.18355e-41, smallest positive bf16 subnormal). "
    "For normal finite magnitudes a >= 2^-126, ulp_bf16(x) = 2^(floor(log2(a)) - 7), "
    "computed bit-exactly via math.frexp/math.ldexp (7 explicit significand bits in bf16). "
    "A step is flagged when (top1_logit - top2_logit) < 2 * ulp_bf16(top1_logit) on either stack."
)


def bf16_ulp(value: float) -> float:
    """Return 1 bf16 ULP at magnitude |value| (symmetric for negatives; 2^-133 at zero/subnormal)."""
    x = float(value)
    if math.isnan(x):
        return math.nan
    if math.isinf(x):
        return math.inf
    a = abs(x)
    if a == 0.0:
        return BF16_MIN_SUBNORMAL
    _mant, exp = math.frexp(a)
    floor_log2 = exp - 1
    if floor_log2 < BF16_MIN_NORMAL_EXP:
        return BF16_MIN_SUBNORMAL
    return math.ldexp(1.0, floor_log2 - BF16_MANTISSA_BITS)


def top2_metrics(logits: np.ndarray) -> dict[str, Any]:
    """Compute top-1, top-2, margin, bf16 ULP at top-1 magnitude, and <2-ULP flag in O(V)."""
    vec = np.asarray(logits, dtype=np.float32).reshape(-1)
    if vec.size < 2:
        raise ValueError(f"Expected logit vector of length >= 2, got {vec.size}")

    top1_idx = int(np.argmax(vec))
    top1_val = float(vec[top1_idx])

    # Deterministic O(V) top-2 search matching argmax lowest-index tie-breaking.
    left_idx = int(np.argmax(vec[:top1_idx])) if top1_idx > 0 else -1
    right_idx = (top1_idx + 1 + int(np.argmax(vec[top1_idx + 1 :]))) if (top1_idx + 1 < vec.size) else -1
    if left_idx < 0:
        top2_idx = right_idx
    elif right_idx < 0:
        top2_idx = left_idx
    else:
        top2_idx = left_idx if float(vec[left_idx]) >= float(vec[right_idx]) else right_idx
    top2_val = float(vec[top2_idx])

    margin = float(np.float64(top1_val) - np.float64(top2_val))
    ulp = bf16_ulp(top1_val)
    two_ulp = 2.0 * ulp
    margin_ulps = float(margin / ulp) if (math.isfinite(ulp) and ulp > 0.0) else math.nan
    low_margin = bool(margin < two_ulp)

    return {
        "top1": top1_idx,
        "top2": top2_idx,
        "top1_logit": top1_val,
        "top2_logit": top2_val,
        "margin": margin,
        "bf16_ulp": ulp,
        "two_bf16_ulp": two_ulp,
        "margin_in_ulps": margin_ulps,
        "low_margin_flagged": low_margin,
    }


def compare_step_logits(
    step_idx: int,
    stock_logits: np.ndarray,
    patched_logits: np.ndarray,
    *,
    stock_input_token: int | None,
    patched_input_token: int | None,
) -> dict[str, Any]:
    """Compare one decode step's stock vs patched logit vectors."""
    s64 = np.asarray(stock_logits, dtype=np.float64).reshape(-1)
    p64 = np.asarray(patched_logits, dtype=np.float64).reshape(-1)
    if s64.shape != p64.shape:
        raise ValueError(f"Logit shape mismatch: stock={s64.shape} vs patched={p64.shape}")

    diff = np.abs(p64 - s64)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    s_norm = float(np.linalg.norm(s64))
    p_norm = float(np.linalg.norm(p64))
    denom = s_norm * p_norm
    cos = float(np.dot(s64, p64) / max(denom, 1e-12))

    s_top = top2_metrics(stock_logits)
    p_top = top2_metrics(patched_logits)
    inputs_identical = True if step_idx == 0 else (stock_input_token == patched_input_token)

    return {
        "step": step_idx,
        "step_1based": step_idx + 1,
        "phase": "prefill_last_token" if step_idx == 0 else "decode_m1",
        "stock_input_token": stock_input_token,
        "patched_input_token": patched_input_token,
        "inputs_identical": inputs_identical,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "cosine_similarity": cos,
        "top1_match": s_top["top1"] == p_top["top1"],
        "stock_top1": s_top["top1"],
        "stock_top2": s_top["top2"],
        "stock_top1_logit": s_top["top1_logit"],
        "stock_top2_logit": s_top["top2_logit"],
        "stock_margin": s_top["margin"],
        "stock_bf16_ulp": s_top["bf16_ulp"],
        "stock_two_bf16_ulp": s_top["two_bf16_ulp"],
        "stock_margin_in_ulps": s_top["margin_in_ulps"],
        "stock_low_margin_flagged": s_top["low_margin_flagged"],
        "patched_top1": p_top["top1"],
        "patched_top2": p_top["top2"],
        "patched_top1_logit": p_top["top1_logit"],
        "patched_top2_logit": p_top["top2_logit"],
        "patched_margin": p_top["margin"],
        "patched_bf16_ulp": p_top["bf16_ulp"],
        "patched_two_bf16_ulp": p_top["two_bf16_ulp"],
        "patched_margin_in_ulps": p_top["margin_in_ulps"],
        "patched_low_margin_flagged": p_top["low_margin_flagged"],
        "low_margin_flagged": bool(s_top["low_margin_flagged"] or p_top["low_margin_flagged"]),
    }


def verify_natural_prompt_source(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Verify frozen natural-text prompt SHA-256 and check current repo doc line match."""
    computed_sha = hashlib.sha256(NATURAL_PROMPT_TEXT.encode("utf-8")).hexdigest()
    if computed_sha != NATURAL_PROMPT_SHA256:
        raise RuntimeError(
            f"NATURAL_PROMPT_TEXT sha256 mismatch: {computed_sha} != {NATURAL_PROMPT_SHA256}"
        )
    doc_path = repo_root / NATURAL_PROMPT_FILE
    matches_repo = False
    if doc_path.exists():
        lines = doc_path.read_text(encoding="utf-8").splitlines()
        if len(lines) >= NATURAL_PROMPT_END_LINE:
            extracted = "\n".join(lines[NATURAL_PROMPT_START_LINE - 1 : NATURAL_PROMPT_END_LINE])
            matches_repo = extracted == NATURAL_PROMPT_TEXT
    return {
        "file": NATURAL_PROMPT_FILE,
        "line_start": NATURAL_PROMPT_START_LINE,
        "line_end": NATURAL_PROMPT_END_LINE,
        "text": NATURAL_PROMPT_TEXT,
        "sha256": computed_sha,
        "matches_current_repo_file": matches_repo,
    }


def _probe_raw_telemetry() -> dict[str, Any]:
    """Capture structured + raw ProcessInfo.thermalState, memory_pressure -Q, and sysctl vm.swapusage."""
    th = probe_thermal()
    mem = probe_memory()

    mp_raw = ""
    try:
        mp_proc = subprocess.run(
            ["memory_pressure", "-Q"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5.0,
        )
        if mp_proc.returncode == 0:
            mp_lines = [ln.strip() for ln in mp_proc.stdout.splitlines() if ln.strip()]
            mp_raw = mp_lines[-1] if mp_lines else ""
    except OSError:
        mp_raw = ""

    swap_raw = ""
    try:
        sw_proc = subprocess.run(
            ["sysctl", "vm.swapusage"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5.0,
        )
        if sw_proc.returncode == 0:
            swap_raw = sw_proc.stdout.strip()
    except OSError:
        swap_raw = ""

    return {
        "thermal_state": th.thermal_state,
        "thermal_raw_value": th.raw_value,
        "thermal_timestamp_utc": th.timestamp_utc,
        "memory_pressure_free_pct": mem.memory_pressure_free_pct,
        "memory_pressure_level": mem.memory_pressure_level,
        "memory_pressure_source": mem.pressure_source,
        "memory_pressure_raw": mp_raw,
        "swap_total_mb": mem.swap_total_mb,
        "swap_used_mb": mem.swap_used_mb,
        "swap_free_mb": mem.swap_free_mb,
        "swapusage_raw": swap_raw,
        "memory_timestamp_utc": mem.timestamp_utc,
        "_mem_snapshot": mem,
    }


def _public_telemetry(snap: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in snap.items() if not k.startswith("_")}


def _run_greedy_steps(
    model: Any,
    prompt_ids: mx.array,
    *,
    gen_tokens: int = 64,
    prefill_step_size: int = 512,
    record_decode_routing: bool = False,
) -> dict[str, Any]:
    """Run greedy decoding for `gen_tokens` steps, returning all per-step fp32 logit vectors."""
    mx.clear_cache()
    cache = model.make_cache()
    logits = prefill_prompt_chunked(model, prompt_ids, cache, prefill_step_size=prefill_step_size)
    first_logits_f32 = logits[:, -1, :].astype(mx.float32)
    mx.eval(first_logits_f32)
    first_logits_np = np.asarray(first_logits_f32, dtype=np.float32).reshape(-1).copy()
    prefill_stats = get_patch_stats() if record_decode_routing else None

    if record_decode_routing:
        reset_patch_stats()

    tok0 = int(np.argmax(first_logits_np))
    generated: list[int] = [tok0]
    step_logits_list: list[np.ndarray] = [first_logits_np]
    cur_tok = mx.array([[tok0]], dtype=mx.int32)

    for _ in range(gen_tokens - 1):
        step_logits = model(cur_tok, cache=cache)
        step_logits_f32 = step_logits[:, -1, :].astype(mx.float32)
        next_y = mx.argmax(step_logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(step_logits_f32, next_y)
        logits_np = np.asarray(step_logits_f32, dtype=np.float32).reshape(-1).copy()
        tid = int(next_y.item())
        np_tid = int(np.argmax(logits_np))
        if tid != np_tid:
            raise RuntimeError(f"Argmax mismatch between mx.argmax ({tid}) and np.argmax ({np_tid})")
        generated.append(tid)
        step_logits_list.append(logits_np)
        cur_tok = next_y

    decode_stats = get_patch_stats() if record_decode_routing else None
    del cache, logits, cur_tok
    mx.clear_cache()
    return {
        "tokens": generated,
        "step_logits": step_logits_list,
        "prefill_patch_stats": prefill_stats,
        "decode_patch_stats": decode_stats,
    }


def _compare_with_baseline_parity_json(
    prompt_results: dict[str, Any],
    baseline_path: Path = PARITY_JSON_PATH,
) -> dict[str, Any]:
    """Compare new step-0 values (and 64 tokens) for synthetic prompts against results/m5/parity.json."""
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "baseline_file": str(baseline_path.relative_to(REPO_ROOT)),
        "baseline_git_commit": baseline.get("git_commit"),
        "baseline_created_utc": baseline.get("created_utc"),
        "prompts": {},
        "any_discrepancy": False,
    }
    for pname in ("short", "1k", "8k"):
        base_pr = baseline["prompts"][pname]
        base_lg = base_pr["first_step_logits"]
        new_pr = prompt_results[pname]
        new_s0 = new_pr["steps"][0]

        max_abs_delta = new_s0["max_abs_diff"] - float(base_lg["max_abs_diff"])
        mean_abs_delta = new_s0["mean_abs_diff"] - float(base_lg["mean_abs_diff"])
        cos_delta = new_s0["cosine_similarity"] - float(base_lg["cosine_similarity"])
        s_margin_delta = new_s0["stock_margin"] - float(base_lg["stock_top1_margin"])
        p_margin_delta = new_s0["patched_margin"] - float(base_lg["patched_top1_margin"])
        stock_toks_same = new_pr["stock_tokens"] == base_pr["stock_tokens"]
        patched_toks_same = new_pr["patched_tokens"] == base_pr["patched_tokens"]

        discrepancy = any(
            [
                abs(max_abs_delta) > 0.0,
                abs(mean_abs_delta) > 1e-12,
                abs(cos_delta) > 1e-12,
                abs(s_margin_delta) > 0.0,
                abs(p_margin_delta) > 0.0,
                new_s0["stock_top1"] != int(base_lg["stock_top1"]),
                new_s0["patched_top1"] != int(base_lg["patched_top1"]),
                not stock_toks_same,
                not patched_toks_same,
            ]
        )
        out["any_discrepancy"] = out["any_discrepancy"] or discrepancy
        out["prompts"][pname] = {
            "baseline_max_abs_diff": float(base_lg["max_abs_diff"]),
            "new_max_abs_diff": new_s0["max_abs_diff"],
            "max_abs_delta": max_abs_delta,
            "baseline_mean_abs_diff": float(base_lg["mean_abs_diff"]),
            "new_mean_abs_diff": new_s0["mean_abs_diff"],
            "mean_abs_delta": mean_abs_delta,
            "baseline_cosine_similarity": float(base_lg["cosine_similarity"]),
            "new_cosine_similarity": new_s0["cosine_similarity"],
            "cosine_delta": cos_delta,
            "baseline_stock_top1": int(base_lg["stock_top1"]),
            "new_stock_top1": new_s0["stock_top1"],
            "baseline_patched_top1": int(base_lg["patched_top1"]),
            "new_patched_top1": new_s0["patched_top1"],
            "baseline_stock_margin": float(base_lg["stock_top1_margin"]),
            "new_stock_margin": new_s0["stock_margin"],
            "stock_margin_delta": s_margin_delta,
            "baseline_patched_margin": float(base_lg["patched_top1_margin"]),
            "new_patched_margin": new_s0["patched_margin"],
            "patched_margin_delta": p_margin_delta,
            "stock_64_tokens_identical_to_baseline": stock_toks_same,
            "patched_64_tokens_identical_to_baseline": patched_toks_same,
            "exact_match_to_baseline": not discrepancy,
        }
    return out


def render_markdown_section(payload: dict[str, Any]) -> str:
    """Render Section 4 to append to results/m5/parity.md."""
    tb = payload["telemetry_before"]
    ta = payload["telemetry_after"]
    nat = payload["natural_prompt"]
    prompts = payload["prompts"]
    bc = payload["baseline_comparison"]

    lines: list[str] = [
        SECTION_MARKER,
        "",
        f"> {payload['thermal_gating_disclosure']}",
        "",
        "### 4.1 Execution Path & Causality",
        "",
        "- **Prefill vs Decode Routing:** Prefill uses the patched `kernel-lang` path (`M > 1`, `225` layers on `half` TG staging + the same `24` `linear_attn.in_proj_b` layers on `float` TG staging); decode steps are `M = 1` and use stock `mx.quantized_matmul` (`0` patched calls during decode). Therefore, per-step diffs come from the prefill KV cache/state (and, if a prompt ever diverges in greedy token selection, from the resulting divergent autoregressive inputs fed to each stack on subsequent steps).",
        f"- **Model / Runtime:** `{payload['model_dir']}` (`mlx=={payload['versions']['mlx']}`, `mlx-lm=={payload['mlx_lm_version']}`, git `{payload['git_commit']}`, `prefill_step_size={payload['prefill_step_size']}`, `fp32_layers={len(payload['fp32_layers'])}`)",
        f"- **Raw Per-Step Data:** [`results/m5/parity_steps.json`](./parity_steps.json) (`{len(prompts)} x {payload['gen_tokens']} = {len(prompts) * payload['gen_tokens']}` step records).",
        "",
        "### 4.2 System Telemetry (Before -> After)",
        "",
        f"- **`ProcessInfo.thermalState`:** `{tb['thermal_state']}` -> `{ta['thermal_state']}`",
        f"- **`memory_pressure -Q`:** `{tb['memory_pressure_free_pct']}%` (`{tb['memory_pressure_level']}`, raw: `{tb['memory_pressure_raw']}`) -> `{ta['memory_pressure_free_pct']}%` (`{ta['memory_pressure_level']}`, raw: `{ta['memory_pressure_raw']}`)",
        f"- **`sysctl vm.swapusage`:** `{tb['swap_used_mb']:.2f} MB` (`{tb['swapusage_raw']}`) -> `{ta['swap_used_mb']:.2f} MB` (`{ta['swapusage_raw']}`)",
        f"- **Swap Growth:** `{payload['swap_delta_mb']:+.2f} MB` (threshold `> {payload['swap_growth_threshold_mb']:.1f} MB`, flagged=`{payload['swap_growth_flagged']}`)",
        "",
        "### 4.3 Natural-Text Prompt Provenance",
        "",
        f"- **Source:** `{nat['file']}`, 1-based lines `{nat['line_start']}–{nat['line_end']}` (`matches_current_repo_file={nat['matches_current_repo_file']}`)",
        f"- **Token Count:** `{prompts['natural']['prompt_len']}` tokens",
        f"- **SHA-256 (UTF-8):** `{nat['sha256']}`",
        "- **Exact Verbatim Text:**",
        "",
        f"> {nat['text']}",
        "",
        "### 4.4 bf16 ULP Formula & Low-Margin Criterion",
        "",
        f"- **Formula:** {payload['bf16_ulp_formula']}",
        "- **Threshold:** Flag any step where `top1_logit - top2_logit < 2 * ulp_bf16(top1_logit)` on **either** stack (stock or patched, each using its own top-1 minus its own top-2).",
        "",
        "### 4.5 Per-Prompt 64-Step Summary",
        "",
        "| Prompt | Len | Identical Tokens | First Div (0-idx) | Worst `max_abs` (step 0-idx) | Min Cosine Sim (step 0-idx) | Low-Margin Flagged (`< 2 ULP`) | Decode (`M=1`) Patched / Stock |",
        "| --- | ---: | :---: | :---: | ---: | ---: | :---: | :---: |",
    ]

    for pname in ("short", "1k", "8k", "natural"):
        pr = prompts[pname]
        div_str = "none" if pr["first_divergence_step"] is None else f"`{pr['first_divergence_step']}` (1-idx `{pr['first_divergence_step_1based']}`)"
        flagged_steps = [f"{r['step']}" for r in pr["low_margin_flagged_steps"]]
        flag_str = (
            f"`{pr['low_margin_flagged_count']}` (steps: {', '.join(flagged_steps)})"
            if flagged_steps
            else "`0`"
        )
        dc = pr["decode_patch_stats"]
        lines.append(
            f"| `{pname}` | `{pr['prompt_len']}` | **`{pr['matching_tokens']}/{pr['gen_tokens']}`** "
            f"({'PASS' if pr['exact_match'] else 'DIVERGED'}) | {div_str} | "
            f"`{pr['worst_max_abs_diff']:.6f}` (`t={pr['worst_max_abs_step']}`) | "
            f"`{pr['min_cosine_similarity']:.8f}` (`t={pr['min_cosine_step']}`) | "
            f"{flag_str} | `{dc['patched_calls_half'] + dc['patched_calls_float']}/{dc['stock_m1_calls']}` |"
        )
    lines.append("")

    # Divergence notes
    lines.extend(["### 4.6 Autoregressive Divergence & Input Trace", ""])
    for pname in ("short", "1k", "8k", "natural"):
        pr = prompts[pname]
        lines.append(f"- **`{pname}`:** {pr['divergence_note']}")
    lines.append("")

    # Low-margin flagged steps table
    lines.extend(["### 4.7 Low-Margin Flagged Steps (`margin < 2 bf16 ULP` on Stock or Patched)", ""])
    all_flagged: list[tuple[str, dict[str, Any]]] = []
    for pname in ("short", "1k", "8k", "natural"):
        for rec in prompts[pname]["low_margin_flagged_steps"]:
            all_flagged.append((pname, rec))
    if not all_flagged:
        lines.append("None — all `256` steps across all 4 prompts had top-1/top-2 margins `>= 2 bf16 ULP` on both stacks.")
    else:
        lines.extend(
            [
                "| Prompt | Step (0-idx / 1-idx) | Stock Top-1 Logit | Stock Margin (ULPs) | Stock `<2 ULP` | Patched Top-1 Logit | Patched Margin (ULPs) | Patched `<2 ULP` | `max_abs_diff` | Top-1 Match |",
                "| --- | :---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | :---: |",
            ]
        )
        for pname, rec in all_flagged:
            lines.append(
                f"| `{pname}` | `{rec['step']}` / `{rec['step_1based']}` | "
                f"`{rec['stock_top1_logit']:.6f}` | `{rec['stock_margin']:.6f}` (`{rec['stock_margin_in_ulps']:.2f}`) | `{rec['stock_low_margin_flagged']}` | "
                f"`{rec['patched_top1_logit']:.6f}` | `{rec['patched_margin']:.6f}` (`{rec['patched_margin_in_ulps']:.2f}`) | `{rec['patched_low_margin_flagged']}` | "
                f"`{rec['max_abs_diff']:.6f}` | `{rec['top1_match']}` |"
            )
    lines.append("")

    # Baseline comparison against results/m5/parity.json
    lines.extend(
        [
            "### 4.8 First-Step Comparison vs Existing `results/m5/parity.json`",
            "",
            "| Prompt | Metric | Existing `parity.json` | New Step-0 | Delta (New - Existing) | Exact Match |",
            "| --- | --- | ---: | ---: | ---: | :---: |",
        ]
    )
    for pname in ("short", "1k", "8k"):
        bp = bc["prompts"][pname]
        lines.append(
            f"| `{pname}` | `max_abs_diff` | `{bp['baseline_max_abs_diff']:.6f}` | `{bp['new_max_abs_diff']:.6f}` | `{bp['max_abs_delta']:+.6e}` | `{bp['max_abs_delta'] == 0.0}` |"
        )
        lines.append(
            f"| `{pname}` | `mean_abs_diff` | `{bp['baseline_mean_abs_diff']:.8f}` | `{bp['new_mean_abs_diff']:.8f}` | `{bp['mean_abs_delta']:+.6e}` | `{abs(bp['mean_abs_delta']) <= 1e-12}` |"
        )
        lines.append(
            f"| `{pname}` | `cosine_similarity` | `{bp['baseline_cosine_similarity']:.10f}` | `{bp['new_cosine_similarity']:.10f}` | `{bp['cosine_delta']:+.6e}` | `{abs(bp['cosine_delta']) <= 1e-12}` |"
        )
        lines.append(
            f"| `{pname}` | `stock_margin` / `patched_margin` | `{bp['baseline_stock_margin']:.6f}` / `{bp['baseline_patched_margin']:.6f}` | `{bp['new_stock_margin']:.6f}` / `{bp['new_patched_margin']:.6f}` | `{bp['stock_margin_delta']:+.6e}` / `{bp['patched_margin_delta']:+.6e}` | `{bp['stock_margin_delta'] == 0.0 and bp['patched_margin_delta'] == 0.0}` |"
        )
        lines.append(
            f"| `{pname}` | `64 tokens identical to baseline` | `64/64` | `stock={bp['stock_64_tokens_identical_to_baseline']}, patched={bp['patched_64_tokens_identical_to_baseline']}` | `—` | `{bp['stock_64_tokens_identical_to_baseline'] and bp['patched_64_tokens_identical_to_baseline']}` |"
        )
    lines.append("")
    if not bc["any_discrepancy"]:
        lines.append("All step-0 metrics and all 64 greedy tokens for `short`, `1k`, and `8k` reproduced `results/m5/parity.json` with zero discrepancy.")
    else:
        lines.append("Discrepancy detected against `results/m5/parity.json`; exact deltas are reported in the table above and in `results/m5/parity_steps.json`.")
    lines.append("")
    return "\n".join(lines)


def append_parity_markdown(
    md_path: Path,
    new_section: str,
    *,
    section_marker: str = SECTION_MARKER,
) -> tuple[bytes, bytes]:
    """Append `new_section` to `md_path` while preserving every existing byte before `section_marker`.

    Returns `(original_prefix_bytes, written_bytes)`.
    """
    existing_bytes = md_path.read_bytes()
    marker_bytes = section_marker.encode("utf-8")
    idx = existing_bytes.find(marker_bytes)
    if idx != -1:
        # Idempotent re-run: strip only the previously appended section and its separator blank line.
        prefix_bytes = existing_bytes[:idx]
        if prefix_bytes.endswith(b"\n\n"):
            prefix_bytes = prefix_bytes[:-1]
    else:
        prefix_bytes = existing_bytes

    separator = b"\n" if prefix_bytes.endswith(b"\n") else b"\n\n"
    section_bytes = new_section.encode("utf-8")
    if not section_bytes.endswith(b"\n"):
        section_bytes += b"\n"
    combined = prefix_bytes + separator + section_bytes
    md_path.write_bytes(combined)
    return prefix_bytes, combined


def _summarize_prompt(
    pname: str,
    pinfo: dict[str, Any],
    stock_res: dict[str, Any],
    patched_res: dict[str, Any],
    tokenizer: Any,
    gen_tokens: int,
) -> dict[str, Any]:
    s_toks: list[int] = stock_res["tokens"]
    p_toks: list[int] = patched_res["tokens"]
    s_logits_list: list[np.ndarray] = stock_res["step_logits"]
    p_logits_list: list[np.ndarray] = patched_res["step_logits"]

    first_div = next((i for i, (a, b) in enumerate(zip(s_toks, p_toks)) if a != b), None)
    matching = sum(1 for a, b in zip(s_toks, p_toks) if a == b)
    exact = s_toks == p_toks

    steps: list[dict[str, Any]] = []
    for t in range(gen_tokens):
        rec = compare_step_logits(
            t,
            s_logits_list[t],
            p_logits_list[t],
            stock_input_token=None if t == 0 else s_toks[t - 1],
            patched_input_token=None if t == 0 else p_toks[t - 1],
        )
        rec["post_divergence"] = False if first_div is None else (t > first_div)
        steps.append(rec)

    worst_step_rec = max(steps, key=lambda r: (r["max_abs_diff"], -r["step"]))
    min_cos_rec = min(steps, key=lambda r: (r["cosine_similarity"], r["step"]))
    pre_div_steps = steps if first_div is None else steps[: first_div + 1]
    pre_worst_rec = max(pre_div_steps, key=lambda r: (r["max_abs_diff"], -r["step"]))
    pre_min_cos_rec = min(pre_div_steps, key=lambda r: (r["cosine_similarity"], r["step"]))
    flagged_steps = [r for r in steps if r["low_margin_flagged"]]

    dc_stats = patched_res["decode_patch_stats"]
    decode_on_stock = (
        dc_stats["patched_calls_half"] == 0
        and dc_stats["patched_calls_float"] == 0
        and dc_stats["stock_m1_calls"] > 0
    )

    if first_div is None:
        divergence_note = (
            f"All {gen_tokens}/{gen_tokens} greedy tokens stayed identical; both stacks received "
            f"identical prompt and autoregressive decode inputs on every step (0..{gen_tokens - 1})."
        )
    else:
        s_tok_text = repr(tokenizer.decode([s_toks[first_div]]))
        p_tok_text = repr(tokenizer.decode([p_toks[first_div]]))
        divergence_note = (
            f"First divergence at step {first_div} (1-based step {first_div + 1}): "
            f"stock chose token {s_toks[first_div]} ({s_tok_text}) vs patched token {p_toks[first_div]} ({p_tok_text}) "
            f"(stock margin={steps[first_div]['stock_margin']:.6f}, patched margin={steps[first_div]['patched_margin']:.6f}, "
            f"max_abs_diff={steps[first_div]['max_abs_diff']:.6f}). "
            f"Because both runs are free-running greedy rollouts, for steps {first_div + 1}..{gen_tokens - 1} "
            f"stock received its own greedy token `stock_tokens[t-1]` and patched received its own greedy token "
            f"`patched_tokens[t-1]` (exact per-step input token IDs are recorded in `parity_steps.json`)."
        )

    out: dict[str, Any] = {
        "prompt_len": pinfo["length"],
        "source": pinfo["source"],
        "gen_tokens": gen_tokens,
        "exact_match": exact,
        "matching_tokens": matching,
        "first_divergence_step": first_div,
        "first_divergence_step_1based": None if first_div is None else first_div + 1,
        "divergence_note": divergence_note,
        "worst_max_abs_diff": worst_step_rec["max_abs_diff"],
        "worst_max_abs_step": worst_step_rec["step"],
        "worst_max_abs_step_1based": worst_step_rec["step_1based"],
        "min_cosine_similarity": min_cos_rec["cosine_similarity"],
        "min_cosine_step": min_cos_rec["step"],
        "min_cosine_step_1based": min_cos_rec["step_1based"],
        "pre_divergence_worst_max_abs_diff": pre_worst_rec["max_abs_diff"],
        "pre_divergence_worst_max_abs_step": pre_worst_rec["step"],
        "pre_divergence_min_cosine_similarity": pre_min_cos_rec["cosine_similarity"],
        "pre_divergence_min_cosine_step": pre_min_cos_rec["step"],
        "min_stock_margin": min(r["stock_margin"] for r in steps),
        "min_patched_margin": min(r["patched_margin"] for r in steps),
        "low_margin_flagged_count": len(flagged_steps),
        "low_margin_flagged_steps": [
            {
                "step": r["step"],
                "step_1based": r["step_1based"],
                "stock_top1_logit": r["stock_top1_logit"],
                "stock_margin": r["stock_margin"],
                "stock_bf16_ulp": r["stock_bf16_ulp"],
                "stock_margin_in_ulps": r["stock_margin_in_ulps"],
                "stock_low_margin_flagged": r["stock_low_margin_flagged"],
                "patched_top1_logit": r["patched_top1_logit"],
                "patched_margin": r["patched_margin"],
                "patched_bf16_ulp": r["patched_bf16_ulp"],
                "patched_margin_in_ulps": r["patched_margin_in_ulps"],
                "patched_low_margin_flagged": r["patched_low_margin_flagged"],
                "max_abs_diff": r["max_abs_diff"],
                "top1_match": r["top1_match"],
            }
            for r in flagged_steps
        ],
        "prefill_patch_stats": patched_res["prefill_patch_stats"],
        "decode_patch_stats": dc_stats,
        "decode_m1_100pct_stock": decode_on_stock,
        "stock_tokens": s_toks,
        "patched_tokens": p_toks,
        "stock_text_preview": tokenizer.decode(s_toks)[:300],
        "patched_text_preview": tokenizer.decode(p_toks)[:300],
        "steps": steps,
    }
    if "natural_meta" in pinfo:
        out["natural_prompt"] = pinfo["natural_meta"]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run M5 per-step 64-token greedy decode parity (patched kernel-lang vs stock mlx-lm)."
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--prefill-step-size", type=int, default=512)
    parser.add_argument(
        "--fp32-layers",
        type=str,
        default="",
        help="Comma-separated layer names for fp32 staging (default: same 24 in_proj_b layers as parity.json).",
    )
    parser.add_argument("--json-out", type=Path, default=PARITY_STEPS_JSON_PATH)
    parser.add_argument("--parity-md", type=Path, default=PARITY_MD_PATH)
    parser.add_argument("--no-append-md", action="store_true", help="Skip appending Section 4 to parity.md")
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
            audit_layers = list(
                json.loads(audit_path.read_text(encoding="utf-8"))["audit"]["recommended_fp32_layers"]
            )
        fp32_layers = sorted(set(DEFAULT_FP32_LAYERS) | set(audit_layers))

    natural_meta = verify_natural_prompt_source(REPO_ROOT)

    tel_before = _probe_raw_telemetry()

    t0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(str(args.model_dir))
    model.eval()
    mx.synchronize()
    print(
        f"[parity-steps] Loaded {args.model_dir.name} in {time.perf_counter() - t0:.2f}s; "
        f"fp32_layers={len(fp32_layers)}",
        flush=True,
    )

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

    prompt_results: dict[str, Any] = {}
    for pname in ("short", "1k", "8k", "natural"):
        pinfo = prompts[pname]
        print(
            f"[parity-steps] Running stock vs patched greedy-{args.gen_tokens} on prompt={pname} (len={pinfo['length']})...",
            flush=True,
        )
        stock_res = _run_greedy_steps(
            model,
            pinfo["tokens"],
            gen_tokens=args.gen_tokens,
            prefill_step_size=args.prefill_step_size,
        )
        with patched_mlx_lm(model, fp32_layers=fp32_layers, track_stats=True):
            patched_res = _run_greedy_steps(
                model,
                pinfo["tokens"],
                gen_tokens=args.gen_tokens,
                prefill_step_size=args.prefill_step_size,
                record_decode_routing=True,
            )

        summary = _summarize_prompt(pname, pinfo, stock_res, patched_res, tokenizer, args.gen_tokens)
        prompt_results[pname] = summary
        print(
            f"  [{pname}] match={summary['matching_tokens']}/{args.gen_tokens} "
            f"| worst_max_abs={summary['worst_max_abs_diff']:.6f} (t={summary['worst_max_abs_step']}) "
            f"| min_cos={summary['min_cosine_similarity']:.8f} (t={summary['min_cosine_step']}) "
            f"| low_margin_flags={summary['low_margin_flagged_count']} "
            f"| decode_m1_stock={summary['decode_m1_100pct_stock']}",
            flush=True,
        )
        # Drop raw logit vectors immediately after summarizing to keep RAM flat.
        del stock_res, patched_res
        mx.clear_cache()

    tel_after = _probe_raw_telemetry()
    swap_delta = tel_after["swap_used_mb"] - tel_before["swap_used_mb"]
    swap_flagged = swap_grew(
        tel_before["_mem_snapshot"],
        tel_after["_mem_snapshot"],
        DEFAULT_SWAP_GROWTH_THRESHOLD_MB,
    )

    baseline_cmp = _compare_with_baseline_parity_json(prompt_results, PARITY_JSON_PATH)

    payload: dict[str, Any] = {
        "milestone": "M5b",
        "stage": "parity_steps",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "git_commit": get_git_commit(),
        "versions": collect_versions(),
        "mlx_lm_version": getattr(mlx_lm, "__version__", "unknown"),
        "model_dir": str(args.model_dir.relative_to(REPO_ROOT)),
        "gen_tokens": args.gen_tokens,
        "prefill_step_size": args.prefill_step_size,
        "half_config": HALF_QMM_CONFIG.label(),
        "float_config": FLOAT_QMM_CONFIG.label(),
        "fp32_layers": sorted(fp32_layers),
        "routing_causality_note": (
            "Prefill uses the patched kernel-lang path (M > 1); decode steps are M = 1 "
            "and use stock mx.quantized_matmul. Therefore per-step diffs come from the "
            "prefill KV cache/state (plus any subsequent divergent autoregressive inputs "
            "if greedy tokens diverge)."
        ),
        "bf16_ulp_formula": BF16_ULP_FORMULA_DESCRIPTION,
        "thermal_gating_disclosure": THERMAL_DISCLOSURE,
        "telemetry_before": _public_telemetry(tel_before),
        "telemetry_after": _public_telemetry(tel_after),
        "swap_delta_mb": swap_delta,
        "swap_growth_threshold_mb": DEFAULT_SWAP_GROWTH_THRESHOLD_MB,
        "swap_growth_flagged": swap_flagged,
        "natural_prompt": natural_meta,
        "all_prompts_exact_match": all(pr["exact_match"] for pr in prompt_results.values()),
        "all_decode_m1_100pct_stock": all(pr["decode_m1_100pct_stock"] for pr in prompt_results.values()),
        "baseline_comparison": baseline_cmp,
        "prompts": prompt_results,
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[parity-steps] Wrote {args.json_out}", flush=True)

    if not args.no_append_md:
        section_md = render_markdown_section(payload)
        append_parity_markdown(args.parity_md, section_md)
        print(f"[parity-steps] Appended Section 4 to {args.parity_md}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
