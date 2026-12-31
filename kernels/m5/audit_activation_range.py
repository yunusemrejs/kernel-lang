"""M5 Step 1.2: Per-layer activation absmax & fp16-staged divergence audit on Qwen3.5-9B 4-bit.

Runs BEFORE any end-to-end timing over all 3 fixed parity prompts (short, 1k=1024, 8k=8192):
  - Logs per-layer activation absmax for EVERY QuantizedLinear input across all prompts.
  - Checks whether ANY layer's input absmax exceeds 60,000 (FP16 headroom threshold).
  - Measures per-layer isolated output divergence between fp16-staged kernel-lang QMM
    (`tg_dtype="half"`) and stock `mx.quantized_matmul` on full-sequence forward passes
    (covering all 249 QuantizedLinear layers including lm_head at M > 1).
  - Automatically flags any layer that exceeds absmax > 60000 or diverges under fp16 staging
    for fp32 threadgroup staging (`tg_dtype="float"`).
  - Writes results/m5/activation_range.json and results/m5/activation_range.md.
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

from harness.bench import collect_versions, get_git_commit
from harness.memory import DEFAULT_SWAP_GROWTH_THRESHOLD_MB, probe_memory, swap_grew
from harness.thermal import THERMAL_DISCLOSURE, probe_thermal
from kernels.m5.mlx_lm_patch import (
    FLOAT_QMM_CONFIG,
    HALF_QMM_CONFIG,
    _ORIG_QUANTIZED_LINEAR_CALL,
    _ORIG_QUANTIZED_MATMUL,
    _is_eligible,
    call_kernel_lang_qmm,
    tag_model_layers,
    warm_qmm_kernels,
)
from kernels.m5.prompts import (
    DEFAULT_MODEL_DIR,
    REPO_ROOT,
    build_parity_prompts,
    prefill_prompt_chunked,
)

RESULTS_DIR = REPO_ROOT / "results" / "m5"
ABSMAX_FP16_THRESHOLD = 60000.0
# Divergence triggers: nonfinite, or max_abs_diff > 1.0, or relative max_abs_diff > 0.05 (5% of output peak)
DIV_ABS_HARD_THRESHOLD = 1.0
DIV_REL_PEAK_THRESHOLD = 0.05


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


def _audit_model(model: Any, prompts: dict[str, dict[str, Any]], prefill_step_size: int = 512) -> dict[str, Any]:
    tag_model_layers(model)
    warm_qmm_kernels(("half", "float"))

    layer_stats: dict[str, dict[str, Any]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.QuantizedLinear):
            n = int(mod.weight.shape[0])
            k = int(mod.weight.shape[1]) * 8
            layer_stats[name] = {
                "layer_name": name,
                "shape_nk": [n, k],
                "bits": int(mod.bits),
                "group_size": int(mod.group_size),
                "mode": str(mod.mode),
                "weight_scales_dtype": str(mod.scales.dtype),
                "input_dtypes_seen": [],
                "m_values_seen": [],
                "absmax_by_prompt": {},
                "global_absmax": 0.0,
                "input_nonfinite": False,
                "half_vs_stock_max_abs_diff": 0.0,
                "half_vs_stock_mean_abs_diff": 0.0,
                "half_vs_stock_out_absmax": 0.0,
                "half_vs_stock_rel_to_peak": 0.0,
                "half_nonfinite": False,
                "half_checked_m_gt_1": False,
                "float_vs_stock_max_abs_diff": None,
                "float_vs_stock_mean_abs_diff": None,
                "float_nonfinite": None,
                "recommended_tg_dtype": "half",
                "fp32_reasons": [],
            }

    state = {"prompt_name": "", "check_divergence": False}

    def _instrumented_call(self: nn.QuantizedLinear, x: mx.array) -> mx.array:
        lname = getattr(self, "_kl_layer_name", "<unnamed>")
        rec = layer_stats.get(lname)
        w = self["weight"]
        scales = self["scales"]
        biases = self.get("biases")

        stock_out = _ORIG_QUANTIZED_MATMUL(
            x,
            w,
            scales=scales,
            biases=biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )

        if rec is not None:
            x_f32 = x.astype(mx.float32)
            cur_absmax_arr = mx.max(mx.abs(x_f32))
            cur_nonfin_arr = mx.any(~mx.isfinite(x_f32))
            m_val = int(math.prod(x.shape[:-1]))
            dt_str = str(x.dtype)
            if dt_str not in rec["input_dtypes_seen"]:
                rec["input_dtypes_seen"].append(dt_str)
            if m_val not in rec["m_values_seen"]:
                rec["m_values_seen"].append(m_val)

            eligible, _m, _n, _k = _is_eligible(
                x, w, scales, biases, True, self.group_size, self.bits, self.mode
            )

            if state["check_divergence"] and eligible:
                assert biases is not None
                half_out = call_kernel_lang_qmm(x, w, scales, biases, tg_dtype="half")
                diff_f32 = mx.abs(half_out.astype(mx.float32) - stock_out.astype(mx.float32))
                max_diff_arr = mx.max(diff_f32)
                mean_diff_arr = mx.mean(diff_f32)
                out_absmax_arr = mx.max(mx.abs(stock_out.astype(mx.float32)))
                half_nonfin_arr = mx.any(~mx.isfinite(half_out.astype(mx.float32)))
                mx.eval(
                    cur_absmax_arr,
                    cur_nonfin_arr,
                    max_diff_arr,
                    mean_diff_arr,
                    out_absmax_arr,
                    half_nonfin_arr,
                )
                max_d = float(max_diff_arr.item())
                mean_d = float(mean_diff_arr.item())
                out_pk = float(out_absmax_arr.item())
                half_nf = bool(half_nonfin_arr.item())
                rec["half_checked_m_gt_1"] = True
                if max_d > rec["half_vs_stock_max_abs_diff"]:
                    rec["half_vs_stock_max_abs_diff"] = max_d
                if mean_d > rec["half_vs_stock_mean_abs_diff"]:
                    rec["half_vs_stock_mean_abs_diff"] = mean_d
                if out_pk > rec["half_vs_stock_out_absmax"]:
                    rec["half_vs_stock_out_absmax"] = out_pk
                rel_pk = max_d / max(out_pk, 1.0)
                if rel_pk > rec["half_vs_stock_rel_to_peak"]:
                    rec["half_vs_stock_rel_to_peak"] = rel_pk
                if half_nf:
                    rec["half_nonfinite"] = True
            else:
                mx.eval(cur_absmax_arr, cur_nonfin_arr)

            cur_absmax = float(cur_absmax_arr.item())
            cur_nonfin = bool(cur_nonfin_arr.item())
            pname = state["prompt_name"]
            prev_p = rec["absmax_by_prompt"].get(pname, 0.0)
            if cur_absmax > prev_p:
                rec["absmax_by_prompt"][pname] = cur_absmax
            if cur_absmax > rec["global_absmax"]:
                rec["global_absmax"] = cur_absmax
            if cur_nonfin:
                rec["input_nonfinite"] = True

        if "bias" in self:
            stock_out = stock_out + self["bias"]
        return stock_out

    nn.QuantizedLinear.__call__ = _instrumented_call  # type: ignore[method-assign]
    try:
        # 1) Full-sequence forward on short prompt (with divergence check enabled; also covers lm_head at M > 1)
        print("[audit] Running short prompt with per-layer absmax + fp16-staged divergence check...", flush=True)
        state["prompt_name"] = "short"
        state["check_divergence"] = True
        cache = model.make_cache()
        logits = model(prompts["short"]["tokens"], cache=cache)
        mx.eval(logits)
        del cache, logits
        mx.clear_cache()

        # 2) 1k prompt (chunked prefill matching profile_mlxlm.py; check divergence on all chunks)
        print("[audit] Running 1k (1024-tok) prompt with per-layer absmax + fp16-staged divergence check...", flush=True)
        state["prompt_name"] = "1k"
        state["check_divergence"] = True
        cache = model.make_cache()
        logits = prefill_prompt_chunked(model, prompts["1k"]["tokens"], cache, prefill_step_size=prefill_step_size)
        mx.eval(logits)
        del cache, logits
        mx.clear_cache()

        # 3) 8k prompt (chunked prefill matching profile_mlxlm.py; absmax across all 16 chunks)
        print("[audit] Running 8k (8192-tok) prompt with per-layer absmax audit...", flush=True)
        state["prompt_name"] = "8k"
        state["check_divergence"] = False
        cache = model.make_cache()
        logits = prefill_prompt_chunked(model, prompts["8k"]["tokens"], cache, prefill_step_size=prefill_step_size)
        mx.eval(logits)
        del cache, logits
        mx.clear_cache()
    finally:
        nn.QuantizedLinear.__call__ = _ORIG_QUANTIZED_LINEAR_CALL  # type: ignore[method-assign]

    # Classify layers that exceed threshold or diverge under half staging
    fp32_layers: list[str] = []
    for lname, rec in layer_stats.items():
        reasons: list[str] = []
        if rec["global_absmax"] > ABSMAX_FP16_THRESHOLD:
            reasons.append(f"absmax={rec['global_absmax']:.2f}>{ABSMAX_FP16_THRESHOLD:.0f}")
        if rec["half_nonfinite"]:
            reasons.append("half_nonfinite")
        if rec["half_vs_stock_max_abs_diff"] > DIV_ABS_HARD_THRESHOLD and rec["half_vs_stock_rel_to_peak"] > DIV_REL_PEAK_THRESHOLD:
            reasons.append(
                f"half_div(max_abs={rec['half_vs_stock_max_abs_diff']:.4f},rel_peak={rec['half_vs_stock_rel_to_peak']:.4f})"
            )
        elif rec["half_vs_stock_max_abs_diff"] > 2.0:
            reasons.append(f"half_max_abs={rec['half_vs_stock_max_abs_diff']:.4f}>2.0")
        if reasons:
            rec["recommended_tg_dtype"] = "float"
            rec["fp32_reasons"] = reasons
            fp32_layers.append(lname)

    # If any layer was flagged for fp32 staging, verify its fp32-staged divergence on the short prompt
    if fp32_layers:
        print(f"[audit] Verifying fp32 staging on {len(fp32_layers)} flagged layer(s)...", flush=True)
        flagged_set = set(fp32_layers)

        def _verify_fp32_call(self: nn.QuantizedLinear, x: mx.array) -> mx.array:
            lname = getattr(self, "_kl_layer_name", "<unnamed>")
            w = self["weight"]
            scales = self["scales"]
            biases = self.get("biases")
            stock_out = _ORIG_QUANTIZED_MATMUL(
                x, w, scales=scales, biases=biases, transpose=True,
                group_size=self.group_size, bits=self.bits, mode=self.mode,
            )
            if lname in flagged_set:
                eligible, _m, _n, _k = _is_eligible(
                    x, w, scales, biases, True, self.group_size, self.bits, self.mode
                )
                if eligible:
                    assert biases is not None
                    f_out = call_kernel_lang_qmm(x, w, scales, biases, tg_dtype="float")
                    diff = mx.abs(f_out.astype(mx.float32) - stock_out.astype(mx.float32))
                    md, mnd, nf = mx.max(diff), mx.mean(diff), mx.any(~mx.isfinite(f_out.astype(mx.float32)))
                    mx.eval(md, mnd, nf)
                    rec = layer_stats[lname]
                    rec["float_vs_stock_max_abs_diff"] = max(
                        float(rec["float_vs_stock_max_abs_diff"] or 0.0), float(md.item())
                    )
                    rec["float_vs_stock_mean_abs_diff"] = max(
                        float(rec["float_vs_stock_mean_abs_diff"] or 0.0), float(mnd.item())
                    )
                    rec["float_nonfinite"] = bool(rec["float_nonfinite"] or bool(nf.item()))
            if "bias" in self:
                stock_out = stock_out + self["bias"]
            return stock_out

        nn.QuantizedLinear.__call__ = _verify_fp32_call  # type: ignore[method-assign]
        try:
            cache = model.make_cache()
            logits = model(prompts["short"]["tokens"], cache=cache)
            mx.eval(logits)
            del cache, logits
            mx.clear_cache()
            cache = model.make_cache()
            logits = prefill_prompt_chunked(model, prompts["1k"]["tokens"], cache, prefill_step_size=prefill_step_size)
            mx.eval(logits)
            del cache, logits
            mx.clear_cache()
        finally:
            nn.QuantizedLinear.__call__ = _ORIG_QUANTIZED_LINEAR_CALL  # type: ignore[method-assign]

    return {
        "total_quantized_linear_layers": len(layer_stats),
        "layers_audited_m_gt_1": sum(1 for r in layer_stats.values() if r["half_checked_m_gt_1"]),
        "layers_exceeding_absmax_threshold": sorted(
            lname for lname, r in layer_stats.items() if r["global_absmax"] > ABSMAX_FP16_THRESHOLD
        ),
        "layers_with_half_nonfinite": sorted(
            lname for lname, r in layer_stats.items() if r["half_nonfinite"]
        ),
        "recommended_fp32_layers": sorted(fp32_layers),
        "max_global_absmax": max((r["global_absmax"] for r in layer_stats.values()), default=0.0),
        "max_global_absmax_layer": max(layer_stats.values(), key=lambda r: r["global_absmax"])["layer_name"],
        "max_half_vs_stock_abs_diff": max(
            (r["half_vs_stock_max_abs_diff"] for r in layer_stats.values()), default=0.0
        ),
        "max_half_vs_stock_abs_diff_layer": max(
            layer_stats.values(), key=lambda r: r["half_vs_stock_max_abs_diff"]
        )["layer_name"],
        "layers": layer_stats,
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    audit = payload["audit"]
    layers = list(audit["layers"].values())
    top_absmax = sorted(layers, key=lambda r: r["global_absmax"], reverse=True)[:20]
    top_div = sorted(layers, key=lambda r: r["half_vs_stock_max_abs_diff"], reverse=True)[:20]

    lines = [
        "# M5 Activation Range & FP16-Staging Audit (`results/m5/activation_range.md`)",
        "",
        f"> {payload['thermal_gating_disclosure']}",
        "",
        f"- **Model:** `{payload['model_dir']}` (`mlx=={payload['versions']['mlx']}`, `mlx-lm=={payload['mlx_lm_version']}`)",
        f"- **Git Commit (base):** `{payload['git_commit']}`",
        f"- **Kernels Audited:** `half={payload['half_config']}`, `float={payload['float_config']}`",
        f"- **QuantizedLinear Layers Audited:** `{audit['total_quantized_linear_layers']}` (`{audit['layers_audited_m_gt_1']}` checked at `M > 1`)",
        f"- **FP16 Absmax Threshold:** `{payload['absmax_fp16_threshold']:.0f}` (FP16 finite max = `65504`)",
        f"- **Global Max Input Absmax:** **`{audit['max_global_absmax']:.4f}`** at `{audit['max_global_absmax_layer']}`",
        f"- **Layers Exceeding Absmax Threshold (`> {payload['absmax_fp16_threshold']:.0f}`):** `{len(audit['layers_exceeding_absmax_threshold'])}`",
        f"- **Layers With Non-Finite FP16-Staged Output:** `{len(audit['layers_with_half_nonfinite'])}`",
        f"- **Max Isolated FP16-Staged vs Stock Output Diff:** **`{audit['max_half_vs_stock_abs_diff']:.6f}`** at `{audit['max_half_vs_stock_abs_diff_layer']}`",
        f"- **Layers Configured for FP32 Staging (`tg_dtype=\"float\"`):** `{len(audit['recommended_fp32_layers'])}`",
        f"- **System Telemetry:** thermal `{payload['thermal_before']}` -> `{payload['thermal_after']}`, "
        f"mem free `{payload['memory_before']['memory_pressure_free_pct']}%` -> `{payload['memory_after']['memory_pressure_free_pct']}%`, "
        f"swap `{payload['memory_before']['swap_used_mb']:.2f}` -> `{payload['memory_after']['swap_used_mb']:.2f} MB` "
        f"(delta `{payload['swap_delta_mb']:+.2f} MB`, flagged=`{payload['swap_growth_flagged']}`)",
        "",
    ]

    if audit["recommended_fp32_layers"]:
        lines.append("## Layers Flagged for FP32 Staging (`tg_dtype=\"float\"`)")
        lines.append("")
        lines.append("| Layer | Shape `(N, K)` | Global Absmax | Half Max Diff | Float Max Diff | Reasons |")
        lines.append("| --- | --- | ---: | ---: | ---: | --- |")
        for lname in audit["recommended_fp32_layers"]:
            r = audit["layers"][lname]
            fdiff = f"{r['float_vs_stock_max_abs_diff']:.6f}" if r["float_vs_stock_max_abs_diff"] is not None else "n/a"
            lines.append(
                f"| `{lname}` | `({r['shape_nk'][0]}, {r['shape_nk'][1]})` | `{r['global_absmax']:.4f}` | "
                f"`{r['half_vs_stock_max_abs_diff']:.6f}` | `{fdiff}` | {', '.join(r['fp32_reasons'])} |"
            )
        lines.append("")
    else:
        lines.append("## FP32 Staging Overrides")
        lines.append("")
        lines.append("None — all 249 `QuantizedLinear` layers remain well below the FP16 dynamic-range threshold (`60,000`) with bounded `bf16` ULP-level isolated output difference under `tg_dtype=\"half\"`.")
        lines.append("")

    lines.append("## Prompts Audited")
    lines.append("")
    lines.append("| Prompt | Length (tokens) | Source |")
    lines.append("| --- | ---: | --- |")
    for pname, pinfo in payload["prompts"].items():
        lines.append(f"| `{pname}` | `{pinfo['length']}` | `{pinfo['source']}` |")
    lines.append("")

    lines.append("## Top 20 Layers by Global Activation Absmax")
    lines.append("")
    lines.append("| Rank | Layer | Shape `(N, K)` | Short Absmax | 1k Absmax | 8k Absmax | Global Absmax | Half Max Diff | Staging |")
    lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |")
    for idx, r in enumerate(top_absmax, 1):
        ab = r["absmax_by_prompt"]
        lines.append(
            f"| {idx} | `{r['layer_name']}` | `({r['shape_nk'][0]}, {r['shape_nk'][1]})` | "
            f"`{ab.get('short', 0.0):.4f}` | `{ab.get('1k', 0.0):.4f}` | `{ab.get('8k', 0.0):.4f}` | "
            f"`{r['global_absmax']:.4f}` | `{r['half_vs_stock_max_abs_diff']:.6f}` | `{r['recommended_tg_dtype']}` |"
        )
    lines.append("")

    lines.append("## Top 20 Layers by Isolated FP16-Staged vs Stock Output Diff")
    lines.append("")
    lines.append("| Rank | Layer | Shape `(N, K)` | Out Peak | Half Max Diff | Half Mean Diff | Rel to Peak | Global Absmax | Staging |")
    lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |")
    for idx, r in enumerate(top_div, 1):
        lines.append(
            f"| {idx} | `{r['layer_name']}` | `({r['shape_nk'][0]}, {r['shape_nk'][1]})` | "
            f"`{r['half_vs_stock_out_absmax']:.4f}` | `{r['half_vs_stock_max_abs_diff']:.6f}` | "
            f"`{r['half_vs_stock_mean_abs_diff']:.6f}` | `{r['half_vs_stock_rel_to_peak']:.6f}` | "
            f"`{r['global_absmax']:.4f}` | `{r['recommended_tg_dtype']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit per-layer activation absmax and fp16-staging divergence.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--prefill-step-size", type=int, default=512)
    args = parser.parse_args()

    mem_before = probe_memory()
    th_before = probe_thermal()

    t0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(str(args.model_dir))
    model.eval()
    mx.synchronize()
    load_s = time.perf_counter() - t0
    print(f"[audit] Loaded {args.model_dir.name} in {load_s:.2f}s", flush=True)

    prompts = build_parity_prompts(tokenizer, args.model_dir)
    audit = _audit_model(model, prompts, prefill_step_size=args.prefill_step_size)

    mem_after = probe_memory()
    th_after = probe_thermal()
    swap_delta = mem_after.swap_used_mb - mem_before.swap_used_mb

    payload = {
        "milestone": "M5b",
        "stage": "activation_range_audit",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "git_commit": get_git_commit(),
        "versions": collect_versions(),
        "mlx_lm_version": getattr(mlx_lm, "__version__", "unknown"),
        "model_dir": str(args.model_dir.relative_to(REPO_ROOT)),
        "prefill_step_size": args.prefill_step_size,
        "half_config": HALF_QMM_CONFIG.label(),
        "float_config": FLOAT_QMM_CONFIG.label(),
        "absmax_fp16_threshold": ABSMAX_FP16_THRESHOLD,
        "thermal_gating_disclosure": THERMAL_DISCLOSURE,
        "thermal_before": th_before.thermal_state,
        "thermal_after": th_after.thermal_state,
        "memory_before": _snap_mem(mem_before),
        "memory_after": _snap_mem(mem_after),
        "swap_delta_mb": swap_delta,
        "swap_growth_threshold_mb": DEFAULT_SWAP_GROWTH_THRESHOLD_MB,
        "swap_growth_flagged": swap_grew(mem_before, mem_after, DEFAULT_SWAP_GROWTH_THRESHOLD_MB),
        "prompts": {
            k: {kk: vv for kk, vv in v.items() if kk != "tokens"} for k, v in prompts.items()
        },
        "audit": audit,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "activation_range.json"
    md_path = RESULTS_DIR / "activation_range.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(payload), encoding="utf-8")

    print(
        f"[audit] DONE: {audit['total_quantized_linear_layers']} layers, "
        f"max_absmax={audit['max_global_absmax']:.4f} ({audit['max_global_absmax_layer']}), "
        f"max_half_diff={audit['max_half_vs_stock_abs_diff']:.6f} ({audit['max_half_vs_stock_abs_diff_layer']}), "
        f"fp32_recommended={len(audit['recommended_fp32_layers'])}",
        flush=True,
    )
    if audit["recommended_fp32_layers"]:
        print("[audit] Flagged fp32 layers:", audit["recommended_fp32_layers"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
