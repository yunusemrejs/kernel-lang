"""Aggregation, Student-t 95% CI, bpw normalization, and non-rounding Markdown report for STEP A."""

from __future__ import annotations

from typing import Any

from harness.stats import fmt_trunc, summarize_series
from model.telemetry import M1_PRO_SPECS, QWEN35_9B_PROJECTION_SHAPES


def _ft(val: float | None, dec: int = 2) -> str:
    if val is None:
        return "n/a"
    return fmt_trunc(float(val), dec)


def _aggregate_runtime_regimes(
    run_log_1k: list[dict[str, Any]],
    run_log_8k: list[dict[str, Any]],
    formats: dict[str, Any],
) -> dict[str, Any]:
    all_logs = list(run_log_1k) + list(run_log_8k)
    runtimes = ("llama_q4_0", "llama_q4_k_m", "mlx_lm_4bit")
    regimes = ("prefill_1k", "prefill_8k", "decode_0", "decode_1k", "decode_8k")

    # Collect clean vs flagged samples per (runtime, regime) and by round for paired ratio CIs
    clean_samples: dict[str, dict[str, list[float]]] = {rt: {rg: [] for rg in regimes} for rt in runtimes}
    flagged_samples: dict[str, dict[str, list[float]]] = {rt: {rg: [] for rg in regimes} for rt in runtimes}
    clean_by_round: dict[str, dict[str, dict[int, float]]] = {rt: {rg: {} for rg in regimes} for rt in runtimes}

    for rec in all_logs:
        rt = rec.get("runtime")
        if rt not in clean_samples:
            continue
        is_flagged = bool(rec.get("flags", {}).get("flagged", False))
        rnd = int(rec.get("round", 0))
        for rg, vals in (rec.get("extracted_samples_ts") or {}).items():
            if rg not in regimes:
                continue
            fvals = [float(v) for v in vals]
            if is_flagged:
                flagged_samples[rt][rg].extend(fvals)
            else:
                clean_samples[rt][rg].extend(fvals)
                if fvals:
                    clean_by_round[rt][rg][rnd] = sum(fvals) / len(fvals)

    bpw_map = {
        "llama_q4_0": float(formats["llama_q4_0"]["bpw_tensor"]),
        "llama_q4_k_m": float(formats["llama_q4_k_m"]["bpw_tensor"]),
        "mlx_lm_4bit": float(formats["mlx_4bit_g64"]["effective_bpw_text"]),
    }
    weight_gb_map = {
        "llama_q4_0": float(formats["llama_q4_0"]["tensor_data_gb"]),
        "llama_q4_k_m": float(formats["llama_q4_k_m"]["tensor_data_gb"]),
        "mlx_lm_4bit": float(formats["mlx_4bit_g64"]["text_tensor_gb"]),
    }
    file_gb_map = {
        "llama_q4_0": float(formats["llama_q4_0"]["file_size_gb"]),
        "llama_q4_k_m": float(formats["llama_q4_k_m"]["file_size_gb"]),
        "mlx_lm_4bit": float(formats["mlx_4bit_g64"]["safetensors_total_gb"]),
    }
    n_layers_map = {
        "llama_q4_0": int(formats["llama_q4_0"]["n_layers"]),
        "llama_q4_k_m": int(formats["llama_q4_k_m"]["n_layers"]),
        "mlx_lm_4bit": int(formats["mlx_4bit_g64"]["n_layers"]),
    }

    agg: dict[str, Any] = {}
    for rt in runtimes:
        bpw = bpw_map[rt]
        w_gb = weight_gb_map[rt]
        n_layers = n_layers_map[rt]
        rt_out: dict[str, Any] = {
            "bpw": bpw,
            "weight_gb": w_gb,
            "file_size_gb": file_gb_map[rt],
            "regimes": {},
        }
        for rg in regimes:
            c_vals = clean_samples[rt][rg]
            f_vals = flagged_samples[rt][rg]
            if not c_vals and not f_vals:
                continue
            active_vals = c_vals if c_vals else f_vals
            c_stats = summarize_series(c_vals) if c_vals else None
            f_stats = summarize_series(f_vals) if f_vals else None
            all_stats = summarize_series(c_vals + f_vals)
            primary = c_stats if c_stats is not None else all_stats
            med_ts = float(primary["median"])
            ms_tok = 1000.0 / med_ts if med_ts > 0 else 0.0
            is_decode = rg.startswith("decode_")
            eff_w_gb_per_tok = w_gb if is_decode else (w_gb / 512.0)
            eff_w_gbs = eff_w_gb_per_tok * med_ts if med_ts > 0 else 0.0
            entry: dict[str, Any] = {
                "used_clean_only": c_stats is not None,
                "n_clean": len(c_vals),
                "n_flagged": len(f_vals),
                "primary": primary,
                "clean_stats": c_stats,
                "flagged_stats": f_stats,
                "all_stats": all_stats,
                "clean_samples_ts": c_vals,
                "flagged_samples_ts": f_vals,
                "ms_per_token": ms_tok,
                "ms_per_layer": ms_tok / n_layers if n_layers > 0 else 0.0,
                # BPW-normalized metrics (prefill streams full weights once per 512-token ubatch; decode once per token)
                "tok_s_x_bpw": med_ts * bpw,
                "effective_weight_gb_per_token": eff_w_gb_per_tok,
                "effective_weight_gbs": eff_w_gbs,
            }
            if is_decode and med_ts > 0:
                entry["weight_bfu_pct"] = (eff_w_gbs / M1_PRO_SPECS["b_peak_gbs"]) * 100.0
            rt_out["regimes"][rg] = entry
        agg[rt] = rt_out

    return {"runtimes": agg, "clean_by_round": clean_by_round}


def _compute_gap_ratio(
    llama_reg: dict[str, Any],
    mlx_reg: dict[str, Any],
    llama_round_map: dict[int, float],
    mlx_round_map: dict[int, float],
    llama_bpw: float,
    mlx_bpw: float,
) -> dict[str, Any]:
    l_p = llama_reg["primary"]
    m_p = mlx_reg["primary"]
    ratio_median = float(l_p["median"]) / float(m_p["median"]) if float(m_p["median"]) > 0 else 0.0
    ratio_mean = float(l_p["mean"]) / float(m_p["mean"]) if float(m_p["mean"]) > 0 else 0.0
    # Conservative cross-CI bounds: [llama_low / mlx_high, llama_high / mlx_low]
    ci_cons_low = float(l_p["ci_95_low"]) / float(m_p["ci_95_high"]) if float(m_p["ci_95_high"]) > 0 else 0.0
    ci_cons_high = float(l_p["ci_95_high"]) / float(m_p["ci_95_low"]) if float(m_p["ci_95_low"]) > 0 else 0.0

    common_rounds = sorted(set(llama_round_map.keys()) & set(mlx_round_map.keys()))
    paired_ratios = [llama_round_map[r] / mlx_round_map[r] for r in common_rounds if mlx_round_map[r] > 0]
    paired_stats = summarize_series(paired_ratios) if paired_ratios else None

    bpw_norm_ratio = (float(l_p["median"]) * llama_bpw) / (float(m_p["median"]) * mlx_bpw) if (float(m_p["median"]) * mlx_bpw) > 0 else 0.0
    return {
        "ratio_median": ratio_median,
        "ratio_mean": ratio_mean,
        "conservative_ci_95_low": ci_cons_low,
        "conservative_ci_95_high": ci_cons_high,
        "paired_round_count": len(paired_ratios),
        "paired_round_ratios": paired_ratios,
        "paired_student_t_95": paired_stats,
        "bpw_normalized_ratio": bpw_norm_ratio,
    }


def _apply_decision_rule(gaps: dict[str, Any]) -> dict[str, Any]:
    # Signal decision rule: close pair is Q4_0 vs MLX; M1 proceeds unless the Q4_0-vs-MLX prefill gap is below 1.15x.
    r1k = float(gaps["q4_0_vs_mlx"]["prefill_1k"]["ratio_median"])
    r8k = float(gaps["q4_0_vs_mlx"]["prefill_8k"]["ratio_median"])
    r_min = min(r1k, r8k)
    r_max = max(r1k, r8k)

    if r_min >= 1.15:
        verdict = "CONTINUE_M1"
        rationale = (
            f"M1 proceeds: format-matched close-pair prefill gap (llama.cpp Q4_0 / mlx-lm 4-bit g64) is "
            f"{_ft(r1k, 3)}x at 1k and {_ft(r8k, 3)}x at 8k — both >= 1.15x threshold under low-swap "
            f"nominal-thermal re-profiling."
        )
    elif r_max < 1.15:
        verdict = "STOP"
        rationale = (
            f"STOP (do not proceed to M1): format-matched close-pair prefill gap (llama.cpp Q4_0 / mlx-lm 4-bit g64) "
            f"shrank below 1.15x ({_ft(r1k, 3)}x at 1k, {_ft(r8k, 3)}x at 8k)."
        )
    else:
        verdict = "BORDERLINE"
        rationale = (
            f"Mixed around 1.15x threshold: format-matched close-pair prefill gap (llama.cpp Q4_0 / mlx-lm 4-bit g64) is "
            f"{_ft(r1k, 3)}x at 1k and {_ft(r8k, 3)}x at 8k; inspect per-op MUL_MAT vs QMM breakdown."
        )
    return {
        "verdict": verdict,
        "threshold": 1.15,
        "close_pair": "llama_q4_0_vs_mlx_lm_4bit_g64",
        "q4_0_vs_mlx_1k_median_ratio": r1k,
        "q4_0_vs_mlx_8k_median_ratio": r8k,
        "q4_k_m_vs_mlx_1k_median_ratio": float(gaps["q4_k_m_vs_mlx"]["prefill_1k"]["ratio_median"]),
        "q4_k_m_vs_mlx_8k_median_ratio": float(gaps["q4_k_m_vs_mlx"]["prefill_8k"]["ratio_median"]),
        "rationale": rationale,
    }


def build_reprofile_summary_and_md(state: dict[str, Any]) -> tuple[dict[str, Any], str]:
    formats = state["formats"]
    agg_res = _aggregate_runtime_regimes(state.get("run_log_1k", []), state.get("run_log_8k", []), formats)
    rts = agg_res["runtimes"]
    cbr = agg_res["clean_by_round"]

    gaps: dict[str, Any] = {"q4_0_vs_mlx": {}, "q4_k_m_vs_mlx": {}}
    for lk, gk in (("llama_q4_0", "q4_0_vs_mlx"), ("llama_q4_k_m", "q4_k_m_vs_mlx")):
        for rg in ("prefill_1k", "prefill_8k", "decode_1k", "decode_8k"):
            if rg in rts[lk]["regimes"] and rg in rts["mlx_lm_4bit"]["regimes"]:
                gaps[gk][rg] = _compute_gap_ratio(
                    rts[lk]["regimes"][rg],
                    rts["mlx_lm_4bit"]["regimes"][rg],
                    cbr[lk][rg],
                    cbr["mlx_lm_4bit"][rg],
                    rts[lk]["bpw"],
                    rts["mlx_lm_4bit"]["bpw"],
                )

    decision = _apply_decision_rule(gaps)
    summary = {
        "runtimes": rts,
        "gaps": gaps,
        "decision": decision,
    }

    # Build clean Markdown report with fmt_trunc (never rounding up)
    fm = formats
    q40 = fm["llama_q4_0"]
    q4k = fm["llama_q4_k_m"]
    mlx = fm["mlx_4bit_g64"]
    cmp_fm = fm["comparison"]

    lines: list[str] = [
        "# M0 Step A — Lower-Swap Re-Profile of Qwen3.5-9B on Apple M1 Pro",
        "",
        f"> **Verdict:** **`{decision['verdict']}`** — {decision['rationale']}",
        ">",
        "> **Thermal Gating Disclosure:** Thermal gating is `ProcessInfo.thermalState` only; GPU-frequency gating via powermetrics is unavailable (no sudo).",
        ">",
        "> **Formatting Disclosure:** All reported decimals are truncated toward zero via `harness/stats.py:fmt_trunc` (`ROUND_DOWN`, never rounded up). 95% confidence intervals use the exact Student-t method from `harness/stats.py:summarize_series`. Flagged runs (`swap_delta > 64 MB` or `thermalState != nominal`) are reported separately and never silently mixed into clean aggregates.",
        "",
        "---",
        "",
        "## 1. Format Match & Effective Bits-Per-Weight (BPW)",
        "",
        "| Artifact | Format | File Size (GB) | Tensor Data (GB) | Logical Params | Tensor BPW | File BPW | Δ BPW vs MLX | Within 0.3 BPW? |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        f"| `Qwen3.5-9B-Q4_0.gguf` | GGUF `Q4_0` | `{_ft(q40['file_size_gb'], 4)}` | `{_ft(q40['tensor_data_gb'], 4)}` | `{q40['n_params']:,}` | `{_ft(q40['bpw_tensor'], 4)}` | `{_ft(q40['bpw_file'], 4)}` | `{_ft(cmp_fm['q4_0_minus_mlx_bpw'], 4)}` | **{'YES' if cmp_fm['q4_0_within_0_3_bpw_of_mlx'] else 'NO'}** |",
        f"| `Qwen3.5-9B-Q4_K_M.gguf` | GGUF `Q4_K_M` | `{_ft(q4k['file_size_gb'], 4)}` | `{_ft(q4k['tensor_data_gb'], 4)}` | `{q4k['n_params']:,}` | `{_ft(q4k['bpw_tensor'], 4)}` | `{_ft(q4k['bpw_file'], 4)}` | `{_ft(cmp_fm['q4_k_m_minus_mlx_bpw'], 4)}` | **{'YES' if cmp_fm['q4_k_m_within_0_3_bpw_of_mlx'] else 'NO'}** |",
        f"| `Qwen3.5-9B-MLX-4bit` | MLX 4-bit affine `g=64` | `{_ft(mlx['safetensors_total_gb'], 4)}` *(all)* / `{_ft(mlx['text_tensor_gb'], 4)}` *(text)* | `{_ft(mlx['text_tensor_gb'], 4)}` *(text)* | `{mlx['text_logical_params']:,}` *(text)* | `{_ft(mlx['effective_bpw_text'], 4)}` | `{_ft(mlx['effective_bpw_all'], 4)}` *(all)* | `0.0000` | baseline |",
        "",
    ]
    if not cmp_fm["q4_0_within_0_3_bpw_of_mlx"]:
        lines.append(
            f"**Format Match Note:** `Q4_0` tensor BPW (`{_ft(q40['bpw_tensor'], 4)}`) differs from MLX 4-bit `g=64` text BPW (`{_ft(mlx['effective_bpw_text'], 4)}`) by `{_ft(cmp_fm['q4_0_minus_mlx_bpw'], 4)}` bpw (`> 0.3` bpw because non-quantized/higher-bit tensors such as `token_embd`/`output`/`Q8_0` raise whole-file GGUF bpw). Both raw and BPW-normalized metrics (`tok/s * bpw` and effective weight GB/tok) are reported below."
        )
    else:
        lines.append(
            f"**Format Match Note:** `Q4_0` tensor BPW (`{_ft(q40['bpw_tensor'], 4)}`) is within `0.3` bpw of MLX 4-bit `g=64` text BPW (`{_ft(mlx['effective_bpw_text'], 4)}`, Δ=`{_ft(cmp_fm['q4_0_minus_mlx_bpw'], 4)}` bpw). `Q4_K_M` (`{_ft(q4k['bpw_tensor'], 4)}` bpw, Δ=`{_ft(cmp_fm['q4_k_m_minus_mlx_bpw'], 4)}` bpw) exceeds `0.3` bpw, so BPW-normalized numbers are also reported below."
        )
    lines.append("")

    # Section 2: Clean Runtime Comparison
    lines += [
        "---",
        "",
        "## 2. Clean End-to-End Runtime Comparison (Alternating Rounds, Prompt Caching OFF)",
        "",
        "Each cell shows **median tok/s** (`sd`, Student-t **95% CI** `[low, high]`, `n` clean / `flagged`), plus format `bpw` and file size.",
        "",
        "| Regime | `llama.cpp` Metal `Q4_0` (`" + _ft(q40["bpw_tensor"], 4) + "` bpw, `" + _ft(q40["file_size_gb"], 3) + "` GB) | `llama.cpp` Metal `Q4_K_M` (`" + _ft(q4k["bpw_tensor"], 4) + "` bpw, `" + _ft(q4k["file_size_gb"], 3) + "` GB) | `mlx-lm` 4-bit `g=64` (`" + _ft(mlx["effective_bpw_text"], 4) + "` bpw text, `" + _ft(mlx["safetensors_total_gb"], 3) + "` GB / `" + _ft(mlx["text_tensor_gb"], 3) + "` GB text) |",
        "| --- | --- | --- | --- |",
    ]

    def _fmt_cell(rt_key: str, rg: str) -> str:
        reg = rts[rt_key]["regimes"].get(rg)
        if not reg:
            return "—"
        p = reg["primary"]
        bpw_str = _ft(rts[rt_key]["bpw"], 3)
        fsize_str = _ft(rts[rt_key]["file_size_gb"], 3)
        tag = "" if reg["used_clean_only"] else " *(incl. flagged; 0 clean)*"
        return (
            f"**`{_ft(p['median'], 2)}`** tok/s (sd `{_ft(p['stddev'], 2)}`, "
            f"95% CI `[{_ft(p['ci_95_low'], 2)}, {_ft(p['ci_95_high'], 2)}]`, "
            f"`n={reg['n_clean']}` clean / `{reg['n_flagged']}` flagged; `{bpw_str}` bpw, `{fsize_str}` GB){tag}"
        )

    for rg_label, rg_key in (
        ("Prefill 1k (`pp1024`)", "prefill_1k"),
        ("Prefill 8k (`pp8192`)", "prefill_8k"),
        ("Decode d=0 (`tg128`)", "decode_0"),
        ("Decode d=1k (`tg128`)", "decode_1k"),
        ("Decode d=8k (`tg128`)", "decode_8k"),
    ):
        lines.append(
            f"| **{rg_label}** | {_fmt_cell('llama_q4_0', rg_key)} | {_fmt_cell('llama_q4_k_m', rg_key)} | {_fmt_cell('mlx_lm_4bit', rg_key)} |"
        )

    # BPW-normalized table
    lines += [
        "",
        "### BPW-Normalized Throughput & Weight-Streaming Comparison",
        "",
        "| Regime | `llama.cpp Q4_0` (`tok/s * bpw` / eff. GB/tok) | `llama.cpp Q4_K_M` (`tok/s * bpw` / eff. GB/tok) | `mlx-lm 4-bit g64` (`tok/s * bpw` / eff. GB/tok) |",
        "| --- | --- | --- | --- |",
    ]
    for rg_label, rg_key in (
        ("Prefill 1k (`pp1024`)", "prefill_1k"),
        ("Prefill 8k (`pp8192`)", "prefill_8k"),
        ("Decode d=1k (`tg128`)", "decode_1k"),
        ("Decode d=8k (`tg128`)", "decode_8k"),
    ):
        cells = []
        for rt_key in ("llama_q4_0", "llama_q4_k_m", "mlx_lm_4bit"):
            reg = rts[rt_key]["regimes"].get(rg_key)
            if not reg:
                cells.append("—")
            else:
                extra = (
                    f", `{_ft(reg['effective_weight_gbs'], 2)}` GB/s (`{_ft(reg['weight_bfu_pct'], 2)}%` BFU)"
                    if reg.get("weight_bfu_pct") is not None
                    else f", `{_ft(reg['effective_weight_gbs'], 2)}` GB/s @ ub=512"
                )
                cells.append(f"`{_ft(reg['tok_s_x_bpw'], 2)}` (`{_ft(reg['effective_weight_gb_per_token'], 4)}` GB/tok{extra})")
        lines.append(f"| **{rg_label}** | {cells[0]} | {cells[1]} | {cells[2]} |")

    # Section 3: Prefill Gap Ratios & Decision Rule
    lines += [
        "",
        "---",
        "",
        "## 3. Prefill Gap Ratio (`llama.cpp / mlx-lm`) & Decision Rule",
        "",
        "| Comparison | Regime | Median Ratio (`llama / mlx`) | Paired Round Ratio Mean & Student-t 95% CI | Conservative Cross-CI Bounds | BPW-Normalized Ratio |",
        "| --- | --- | ---: | --- | --- | ---: |",
    ]
    for comp_label, gk in (("`llama.cpp Q4_0` / `mlx-lm`", "q4_0_vs_mlx"), ("`llama.cpp Q4_K_M` / `mlx-lm`", "q4_k_m_vs_mlx")):
        for rg_label, rg_key in (("Prefill 1k (`pp1024`)", "prefill_1k"), ("Prefill 8k (`pp8192`)", "prefill_8k"), ("Decode 1k (`tg128`)", "decode_1k"), ("Decode 8k (`tg128`)", "decode_8k")):
            g = gaps[gk].get(rg_key)
            if not g:
                continue
            ps = g.get("paired_student_t_95")
            if ps and ps["n"] >= 2:
                paired_str = f"`{_ft(ps['mean'], 3)}x` (`[{_ft(ps['ci_95_low'], 3)}x, {_ft(ps['ci_95_high'], 3)}x]`, `n={ps['n']}`)"
            elif ps and ps["n"] == 1:
                paired_str = f"`{_ft(ps['mean'], 3)}x` (`n=1`)"
            else:
                paired_str = "n/a (0 paired clean rounds)"
            lines.append(
                f"| {comp_label} | **{rg_label}** | **`{_ft(g['ratio_median'], 3)}x`** | {paired_str} | "
                f"`[{_ft(g['conservative_ci_95_low'], 3)}x, {_ft(g['conservative_ci_95_high'], 3)}x]` | `{_ft(g['bpw_normalized_ratio'], 3)}x` |"
            )

    lines += [
        "",
        f"**Decision Rule Applied (close pair `llama.cpp Q4_0` vs `mlx-lm 4-bit g64`; M1 proceeds unless Q4_0-vs-MLX prefill gap `< 1.15x`):** **`{decision['verdict']}`** — {decision['rationale']}",
        "",
    ]

    # Section 4: Flagged Runs (Reported Separately)
    all_logs = list(state.get("run_log_1k", [])) + list(state.get("run_log_8k", []))
    flagged_logs = [r for r in all_logs if r.get("flags", {}).get("flagged")]
    lines += [
        "---",
        "",
        "## 4. Telemetry, Heavy Processes & Flagged Runs",
        "",
        "### Pre-Measurement Heavy Processes (RSS Snapshot)",
        "",
    ]
    pre_t = state.get("pre_measurement_telemetry", {})
    lines.append(
        f"- **Thermal:** `{pre_t.get('thermal', {}).get('thermal_state', 'unknown')}` | "
        f"**Memory Free %:** `{pre_t.get('memory_pressure', {}).get('free_pct')}%` | "
        f"**Swap Used:** `{_ft(pre_t.get('swapusage', {}).get('used_mb'), 2)} MB` / `{_ft(pre_t.get('swapusage', {}).get('total_mb'), 2)} MB` | "
        f"**Disk Free (`~`):** `{_ft(pre_t.get('disk_home', {}).get('avail_gib'), 2)} GiB`"
    )
    lines.append("- **GPU-frequency gating:** `powermetrics` unavailable (no sudo); `ProcessInfo.thermalState` only.")
    lines += [
        "",
        "| PID | RSS (MB) | Process |",
        "| ---: | ---: | --- |",
    ]
    for proc in pre_t.get("top_processes_rss", [])[:8]:
        lines.append(f"| `{proc['pid']}` | `{_ft(proc['rss_mb'], 1)}` | `{proc['comm']}` |")

    lines += [
        "",
        f"### Per-Run Telemetry Log (`{len(all_logs)}` total runs: `{len(all_logs) - len(flagged_logs)}` clean, `{len(flagged_logs)}` flagged)",
        "",
        "| Round | Runtime | Regime | Attempt | Samples (tok/s) | Thermal (B→A) | Mem Free % (B→A) | Swap MB (B→A, Δ) | Status |",
        "| :---: | --- | --- | :---: | --- | :---: | :---: | --- | --- |",
    ]
    for rec in all_logs:
        td = rec.get("telemetry_summary", {})
        fl = rec.get("flags", {})
        vals_str = ", ".join(
            f"{k}:[" + ",".join(_ft(x, 2) for x in vs) + "]"
            for k, vs in (rec.get("extracted_samples_ts") or {}).items()
        )
        status = f"**FLAGGED** (`{'; '.join(fl.get('reasons', []))}`)" if fl.get("flagged") else "clean"
        lines.append(
            f"| R{rec.get('round')} | `{rec.get('runtime')}` | `{rec.get('regime_cmd')}` | {rec.get('attempt')} | "
            f"`{vals_str}` | `{td.get('thermal_before')}→{td.get('thermal_after')}` | "
            f"`{td.get('memory_pressure_free_pct_before')}%→{td.get('memory_pressure_free_pct_after')}%` | "
            f"`{_ft(td.get('swap_used_mb_before'), 1)}→{_ft(td.get('swap_used_mb_after'), 1)}` (Δ `{_ft(td.get('swap_delta_mb'), 1)}`) | {status} |"
        )

    lines += [
        "",
        "### Flagged Runs Summary (Excluded from Clean Aggregates Above)",
        "",
    ]
    if flagged_logs:
        lines += [
            "| Runtime | Regime | Flagged Samples (tok/s) | Median (Flagged) |",
            "| --- | --- | --- | ---: |",
        ]
        for rt_key in ("llama_q4_0", "llama_q4_k_m", "mlx_lm_4bit"):
            for rg_key, reg in rts[rt_key]["regimes"].items():
                if reg["n_flagged"] > 0 and reg["flagged_stats"]:
                    f_s = ", ".join(_ft(x, 2) for x in reg["flagged_samples_ts"])
                    lines.append(f"| `{rt_key}` | `{rg_key}` | `[{f_s}]` | `{_ft(reg['flagged_stats']['median'], 2)}` |")
    else:
        lines.append("No runs were flagged (`swap_delta <= 64 MB` and `thermalState == nominal` across all runs).")

    # Section 5: Per-Op Matched Benchmark Table (llama.cpp test-backend-ops vs MLX quantized_matmul)
    ops_llama = state.get("ops_llama", {}).get("results", {})
    ops_mlx = state.get("ops_mlx", {}).get("results", {})
    if ops_llama and ops_mlx:
        lines += [
            "",
            "---",
            "",
            "## 5. Per-Op Matched Breakdown: `llama.cpp` Metal `MUL_MAT` (`test-backend-ops`) vs MLX `quantized_matmul`",
            "",
            "All three formats have identical per-tensor weight density (`4.50 bpw`: `Q4_0`=18B/32, `Q4_K`=144B/256, `MLX 4-bit affine g=64`=36B/64). `llama.cpp` uses `F32` activations/outputs; MLX uses `bfloat16` activations/outputs. M1 Pro peak: `5.3 TFLOP/s` FP16/BF16, `200 GB/s` DRAM.",
            "",
        ]
        for m_tok in (1024, 8192):
            mk = f"m{m_tok}"
            q40_m = ops_llama.get("Q4_0", {}).get(mk, {})
            q4k_m = ops_llama.get("Q4_K", {}).get(mk, {})
            mlx_m = ops_mlx.get(mk, {})
            lines += [
                f"### Token Count `M = {m_tok}`",
                "",
                "| Projection Shape (`K → N`, ops/model) | `llama.cpp Q4_0` (`us/op` / `TFLOP/s` / `GB/s`) | `llama.cpp Q4_K` (`us/op` / `TFLOP/s` / `GB/s`) | `MLX 4-bit g64` (`us/op`, 95% CI / `TFLOP/s` / `GB/s`) | Ratio (`MLX us / Q4_0 us`) | Ratio (`MLX us / Q4_K us`) |",
                "| --- | --- | --- | --- | ---: | ---: |",
            ]
            for sh in QWEN35_9B_PROJECTION_SHAPES:
                sn = sh["name"]
                s40 = q40_m.get("shapes", {}).get(sn)
                s4k = q4k_m.get("shapes", {}).get(sn)
                smx = mlx_m.get("shapes", {}).get(sn)
                if not (s40 and s4k and smx):
                    continue
                u40 = s40["us_per_op"]["median"]
                u4k = s4k["us_per_op"]["median"]
                umx = smx["us_per_op"]["median"]
                r40 = umx / u40 if u40 > 0 else 0.0
                r4k = umx / u4k if u4k > 0 else 0.0
                lines.append(
                    f"| `{sn}` (`{sh['k']}→{sh['n']}`, `×{sh['ops_per_model']}`) | "
                    f"`{_ft(u40, 1)} us` (sd `{_ft(s40['us_per_op']['stddev'], 1)}`) · `{_ft(s40['tflops']['median'], 3)} TF/s` · `{_ft(s40['si_gbs']['median'], 2)} GB/s` | "
                    f"`{_ft(u4k, 1)} us` (sd `{_ft(s4k['us_per_op']['stddev'], 1)}`) · `{_ft(s4k['tflops']['median'], 3)} TF/s` · `{_ft(s4k['si_gbs']['median'], 2)} GB/s` | "
                    f"`{_ft(umx, 1)} us` (`[{_ft(smx['us_per_op']['ci_95_low'], 1)}, {_ft(smx['us_per_op']['ci_95_high'], 1)}]`) · `{_ft(smx['tflops']['median'], 3)} TF/s` · `{_ft(smx['si_gbs']['median'], 2)} GB/s` | "
                    f"**`{_ft(r40, 3)}x`** | **`{_ft(r4k, 3)}x`** |"
                )
            w40 = q40_m.get("weighted_32L_summary", {})
            w4k = q4k_m.get("weighted_32L_summary", {})
            wmx = mlx_m.get("weighted_32L_summary", {})
            if w40 and w4k and wmx:
                wr40 = wmx["total_ms"] / w40["total_ms"] if w40["total_ms"] > 0 else 0.0
                wr4k = wmx["total_ms"] / w4k["total_ms"] if w4k["total_ms"] > 0 else 0.0
                lines.append(
                    f"| **Weighted 32-Layer Total (`248` ops)** | "
                    f"**`{_ft(w40['total_ms'], 2)} ms`** · `{_ft(w40['effective_tflops'], 3)} TF/s` (`{_ft(w40['effective_mfu_pct'], 2)}%` MFU) | "
                    f"**`{_ft(w4k['total_ms'], 2)} ms`** · `{_ft(w4k['effective_tflops'], 3)} TF/s` (`{_ft(w4k['effective_mfu_pct'], 2)}%` MFU) | "
                    f"**`{_ft(wmx['total_ms'], 2)} ms`** · `{_ft(wmx['effective_tflops'], 3)} TF/s` (`{_ft(wmx['effective_mfu_pct'], 2)}%` MFU) | "
                    f"**`{_ft(wr40, 3)}x`** | **`{_ft(wr4k, 3)}x`** |"
                )
            lines.append("")

    # Optional GGML perf probe snippet
    probe = state.get("ggml_perf_probe_q4_0")
    if probe and probe.get("perf_lines"):
        lines += [
            "### `llama-cli` Q4_0 Prompt-Eval Perf Probe (`pp1020`, `-fa on`)",
            "",
            "```text",
            *probe["perf_lines"][-12:],
            "```",
            "",
        ]

    return summary, "\n".join(lines) + "\n"
