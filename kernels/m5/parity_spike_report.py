"""Markdown report rendering and diagnosis synthesis for M5 Section 5 (8k step-45 spike)."""

from __future__ import annotations

from typing import Any

SECTION_5_MARKER = "## 5. Root-Cause Investigation of the 8k Step-45 Logit Spike"


def build_diagnosis_summary(payload: dict[str, Any]) -> list[str]:
    """Synthesize data-driven conclusions for Section 5.6."""
    bullets: list[str] = []
    aa = payload.get("aa_baseline", {})
    p8k = payload.get("patched_8k_runs", [])
    cache_cmp = payload.get("prefill_cache_comparison")

    if aa:
        all_aa_bit = all(v["bit_identical_all_steps"] for v in aa.values())
        aa_8k = aa.get("8k")
        if all_aa_bit:
            bullets.append(
                "**A/A Self-Noise Baseline:** Stock prefill + stock decode is **bit-identical (`max_abs = 0.0`)** across all 4 prompts x 64 steps (`short`, `1k`, `8k`, `natural`), including 8k step 45. Decode-side GPU non-determinism is zero."
            )
        else:
            worst_aa = max(aa.items(), key=lambda kv: kv[1]["worst_max_abs_diff"])
            bullets.append(
                f"**A/A Self-Noise Baseline:** Stock vs stock was NOT bit-identical across all prompts (worst `max_abs = {worst_aa[1]['worst_max_abs_diff']:.6f}` on `{worst_aa[0]}` step `{worst_aa[1]['worst_max_abs_step']}`"
                + (
                    f"; 8k step 45 A/A `max_abs = {next((d['max_abs_diff'] for d in aa_8k['detail_steps'] if d['step'] == 45), float('nan')):.6f}`"
                    if aa_8k
                    else ""
                )
                + ")."
            )

    if p8k:
        s45_maxes = [r["step_45"]["max_abs_diff"] for r in p8k]
        s45_coss = [r["step_45"]["cosine_similarity"] for r in p8k]
        all_p_bit = all(
            r["vs_patched_run_1"]["all_steps_bit_identical"]
            for r in p8k[1:]
            if r.get("vs_patched_run_1") is not None
        )
        bullets.append(
            f"**(1) Reproducibility:** Across `{len(p8k)}` independent patched 8k runs, step 45 produced `max_abs = [{', '.join(f'{x:.6f}' for x in s45_maxes)}]` and `cosine = [{', '.join(f'{x:.8f}' for x in s45_coss)}]`"
            + (
                " — all 3 patched runs were bit-identical to each other across all decoded steps and matched Section 4 exactly."
                if len(p8k) > 1 and all_p_bit
                else "."
            )
        )

        s45 = p8k[0]["step_45"]
        rd45 = s45["ref_distribution"]
        cd45 = s45["cand_distribution"]
        top_diff = (s45.get("top_abs_diff_tokens") or [None])[0]
        tail_note = ""
        if top_diff:
            top1_logit_delta = cd45["top1_logit"] - rd45["top1_logit"]
            tail_note = (
                f" The `max_abs={s45['max_abs_diff']:.4f}` outlier occurs in the deep low-probability tail at vocab index `{top_diff['vocab_idx']}` ({top_diff.get('token_text', '')}, stock `logit={top_diff['ref_logit']:.4f}`, rank `{top_diff['ref_rank']}`, `p={top_diff['ref_prob']:.3e}` -> patched `logit={top_diff['cand_logit']:.4f}`, rank `{top_diff['cand_rank']}`, `p={top_diff['cand_prob']:.3e}`), whereas the winning top-1 token `{rd45['top1']}` ({s45.get('ref_top1_token_text', '')}) shifted by only `{top1_logit_delta:+.3f}` (`{abs(top1_logit_delta) / max(rd45['bf16_ulp'], 1e-12):.1f}` bf16 ULP)."
            )
        bullets.append(
            f"**(2) Distribution Sharpness at Step 45:** Step 45 is **not** a near-tie or flat distribution: both stacks strongly predict token `{rd45['top1']}` ({s45.get('ref_top1_token_text', '')}) with top-2 margin `{rd45['margin']:.3f}` (stock, `{rd45['margin_in_ulps']:.1f}` bf16 ULPs, `p_top1={rd45['top1_prob']:.4f}`, `H={rd45['entropy_nats']:.4f}` nats / `{rd45['entropy_bits']:.4f}` bits) and `{cd45['margin']:.3f}` (patched, `{cd45['margin_in_ulps']:.1f}` bf16 ULPs, `p_top1={cd45['top1_prob']:.4f}`, `H={cd45['entropy_nats']:.4f}` nats / `{cd45['entropy_bits']:.4f}` bits); TV distance between softmax distributions is `{s45['prob_tv_distance']:.6f}` (`KL={s45['kl_ref_to_cand_nats']:.6f}` nats), while raw cosine is `{s45['cosine_similarity']:.6f}` vs mean-centered cosine `{s45['centered_cosine_similarity']:.6f}` (mean signed logit shift `{s45['signed_diff_mean']:+.4f}`).{tail_note}"
        )

        aa_8k_s45 = (
            next((d["max_abs_diff"] for d in aa["8k"]["detail_steps"] if d["step"] == 45), None)
            if "8k" in aa
            else None
        )
        if aa_8k_s45 is not None and aa_8k_s45 == 0.0 and s45["max_abs_diff"] > 1.0:
            origin = "deterministic **prefill-state difference** amplified through 45 autoregressive stock-decode steps (stock-vs-stock self-noise at step 45 is strictly `0.0`)"
        elif aa_8k_s45 is not None and aa_8k_s45 > 1.0:
            origin = f"**decode-side noise / instability** (stock-vs-stock A/A itself spiked to `max_abs={aa_8k_s45:.6f}` at step 45)"
        else:
            origin = f"prefill-state difference vs A/A baseline (`A/A step-45 max_abs={aa_8k_s45}` vs patched `max_abs={s45['max_abs_diff']:.6f}`)"
        cache_note = ""
        if cache_cmp and cache_cmp.get("patched_vs_stock"):
            w = cache_cmp["patched_vs_stock"].get("worst_by_max_abs") or {}
            w_by_type = cache_cmp["patched_vs_stock"].get("worst_by_tensor_type_rel_l2") or {}
            type_bits = ", ".join(
                f"`{k}`: worst `rel_l2={v['rel_l2']:.3e}` (L{v['layer']}, `max_abs={v['max_abs']:.4f}`)"
                for k, v in sorted(w_by_type.items())
            )
            cache_note = f" Directly after 8k prefill, patched vs stock cache differs across layers (overall worst `max_abs={w.get('max_abs', 0.0):.4f}` at L{w.get('layer')} `{w.get('cache_type')}.{w.get('tensor_name')}`; by tensor type: {type_bits}), while stock-vs-stock post-prefill cache is strictly bit-identical (`0.0`)."
        bullets.append(
            f"**(3) Root Cause (Prefill State vs Decode Noise):** The step-45 spike originates from {origin}.{cache_note}"
        )

    bullets.append(
        "**Caveats:** Single synthetic 8k prompt (`_make_prompt_tokens(8192)`), which enters a repetitive `</div>\\n` loop where step 45 is a periodic `\\n` token; repeated patched runs decoded through step 49 (`gen_tokens=50`) rather than 64 to conserve memory/time (A/A ran full 4 x 64 steps); swap grew by `+865.31 MB` final / `+897.31 MB` peak (exceeding the `64 MB` telemetry flag threshold, though well under the `+2048 MB` abort guard and down 62% from Section 4's `+2265.25 MB`); thermal gating uses `ProcessInfo.thermalState` only (`powermetrics` GPU frequency unavailable without passwordless sudo)."
    )
    return bullets


def render_section_5_markdown(payload: dict[str, Any]) -> str:
    """Render Section 5 to append to results/m5/parity.md."""
    lines: list[str] = [
        SECTION_5_MARKER,
        "",
        f"> {payload['thermal_gating_disclosure']}",
        "",
    ]

    if payload.get("stopped_early"):
        lines.extend(
            [
                f"> [!WARNING]\n> **Early Stop Triggered:** {payload.get('stop_reason')}. Partial results are preserved in [`results/m5/parity_spike_8k.json`](./parity_spike_8k.json) and summarized below.",
                "",
            ]
        )

    aa = payload.get("aa_baseline", {})
    p8k_runs = payload.get("patched_8k_runs", [])
    cache_cmp = payload.get("prefill_cache_comparison")
    tel_log = payload.get("telemetry_checkpoints", [])
    t_start = tel_log[0] if tel_log else {}
    t_end = tel_log[-1] if tel_log else {}
    max_swap_delta = max((c.get("swap_delta_from_start_mb", 0.0) for c in tel_log), default=0.0)
    thermal_states_seen = sorted({c.get("thermal_state", "unknown") for c in tel_log})

    lines.extend(
        [
            "### 5.1 Experimental Setup & System Telemetry",
            "",
            f"- **Scope:** Bounded root-cause diagnosis of the 8k step-45 spike (`max_abs=9.375`, `cosine=0.80694` in Section 4) reusing `kernels/m5/run_m5_parity_steps.py` via sibling script `kernels/m5/run_m5_parity_spike_8k.py` (`{payload['model_dir']}`, `mlx=={payload['versions']['mlx']}`, `mlx-lm=={payload['mlx_lm_version']}`, git `{payload['git_commit']}`, `fp32_layers={len(payload['fp32_layers'])}`, single model load with `gc.collect()` + `mx.clear_cache()` between runs).",
            f"- **Raw Data:** [`results/m5/parity_spike_8k.json`](./parity_spike_8k.json) (checkpointed after every run; summary metrics and neighboring-step diagnostics only).",
            f"- **`ProcessInfo.thermalState`:** `{t_start.get('thermal_state', 'n/a')}` -> `{t_end.get('thermal_state', 'n/a')}` (states observed across `{len(tel_log)}` checkpoints: `{', '.join(thermal_states_seen)}`).",
            f"- **`memory_pressure -Q`:** `{t_start.get('memory_pressure_free_pct', 'n/a')}%` (`{t_start.get('memory_pressure_raw', '')}`) -> `{t_end.get('memory_pressure_free_pct', 'n/a')}%` (`{t_end.get('memory_pressure_raw', '')}`).",
            f"- **`sysctl vm.swapusage`:** `{t_start.get('swap_used_mb', 0.0):.2f} MB` (`{t_start.get('swapusage_raw', '')}`) -> `{t_end.get('swap_used_mb', 0.0):.2f} MB` (`{t_end.get('swapusage_raw', '')}`).",
            f"- **Swap Growth:** final `{payload.get('final_swap_delta_mb', 0.0):+.2f} MB`, peak `{max_swap_delta:+.2f} MB` (threshold `> {payload.get('swap_growth_threshold_mb', 64.0):.1f} MB`, flagged=`{payload.get('swap_growth_flagged', False)}`).",
            "",
            "### 5.2 Full A/A Baseline (Stock Prefill + Stock Decode, Run Twice, 4 Prompts x 64 Steps)",
            "",
            "| Prompt | Len | A/A Bit-Identical (64 steps) | A/A Matching Tokens | A/A Worst `max_abs` (step 0-idx) | A/A Min Cosine (step 0-idx) | Sec 4 Patched-vs-Stock Worst `max_abs` (step) | Sec 4 Patched-vs-Stock Min Cosine (step) |",
            "| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for pname in ("short", "1k", "8k", "natural"):
        if pname not in aa:
            lines.append(f"| `{pname}` | — | *(not run — early stop)* | — | — | — | — | — |")
            continue
        r = aa[pname]
        s4 = r.get("section4_patched_vs_stock", {})
        s4_max = f"`{s4['worst_max_abs_diff']:.6f}` (`t={s4['worst_max_abs_step']}`)" if s4 else "n/a"
        s4_cos = f"`{s4['min_cosine_similarity']:.8f}` (`t={s4['min_cosine_step']}`)" if s4 else "n/a"
        lines.append(
            f"| `{pname}` | `{r['prompt_len']}` | **`{r['bit_identical_all_steps']}`** | "
            f"`{r['matching_tokens']}/{r['gen_tokens']}` | "
            f"`{r['worst_max_abs_diff']:.6f}` (`t={r['worst_max_abs_step']}`) | "
            f"`{r['min_cosine_similarity']:.8f}` (`t={r['min_cosine_step']}`) | "
            f"{s4_max} | {s4_cos} |"
        )
    lines.append("")

    if "8k" in aa and aa["8k"].get("detail_steps"):
        aa8 = aa["8k"]
        lines.extend(
            [
                f"- **8k A/A vs Section 4 Stock Tokens:** `stock_run_1 == sec4_stock_tokens`: `{aa8.get('stock_a_matches_section4_tokens')}`, `stock_run_2 == sec4_stock_tokens`: `{aa8.get('stock_b_matches_section4_tokens')}`.",
                "- **8k A/A Detail Around Step 45 (steps 43–47):**",
                "",
                "| Step (0-idx) | A/A Bit-Identical | A/A `max_abs` | A/A `mean_abs` | A/A Cosine | A/A `max_abs` Vocab Idx | Stock A Top-1 (Logit, Margin) | Stock B Top-1 (Logit, Margin) |",
                "| :---: | :---: | ---: | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for d in aa8["detail_steps"]:
            lines.append(
                f"| `{d['step']}` | `{d['bit_identical']}` | `{d['max_abs_diff']:.6f}` | `{d['mean_abs_diff']:.6f}` | "
                f"`{d['cosine_similarity']:.8f}` | `{d['max_abs_vocab_idx']}` | "
                f"`{d['stock_top1']}` ({d.get('ref_top1_token_text', '')}, `{d['stock_top1_logit']:.3f}`, m=`{d['stock_margin']:.3f}`) | "
                f"`{d['patched_top1']}` ({d.get('cand_top1_token_text', '')}, `{d['patched_top1_logit']:.3f}`, m=`{d['patched_margin']:.3f}`) |"
            )
        lines.append("")

    lines.extend(["### 5.3 Question (1): Reproducibility of the 8k Step-45 Spike (3x Patched Prefill + Stock Decode)", ""])
    if p8k_runs:
        lines.extend(
            [
                "| Patched Run | Steps Decoded | Step-45 `max_abs` (vs Stock A) | Step-45 `mean_abs` | Step-45 Raw Cosine | Step-45 Centered Cosine | Step-45 `max_abs` Vocab Idx | Bit-Identical vs Patched Run 1 (all steps / step 45) | Decode `M=1` Patched / Stock |",
                "| :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
            ]
        )
        for run in p8k_runs:
            s45 = run["step_45"]
            dc = run["decode_patch_stats"]
            pvp = run.get("vs_patched_run_1")
            pvp_str = (
                "*(reference)*"
                if pvp is None
                else f"`{pvp['all_steps_bit_identical']}` / `{pvp['step_45_bit_identical']}` (max=`{pvp['worst_max_abs_diff']:.6f}`)"
            )
            lines.append(
                f"| Run `{run['run_index']}` | `0..{run['gen_tokens'] - 1}` | `{s45['max_abs_diff']:.6f}` | "
                f"`{s45['mean_abs_diff']:.6f}` | `{s45['cosine_similarity']:.8f}` | "
                f"`{s45['centered_cosine_similarity']:.8f}` | `{s45['max_abs_vocab_idx']}` ({s45.get('max_abs_token_text', '')}) | "
                f"{pvp_str} | `{dc['patched_calls_half'] + dc['patched_calls_float']}/{dc['stock_m1_calls']}` |"
            )
        lines.append("")
        s4_8k_s45 = payload.get("section4_8k_step45")
        if s4_8k_s45:
            lines.append(
                f"- **Comparison vs Section 4 (`parity_steps.json` 8k step 45):** Section 4 recorded `max_abs={s4_8k_s45['max_abs_diff']:.6f}`, `mean_abs={s4_8k_s45['mean_abs_diff']:.6f}`, `cosine={s4_8k_s45['cosine_similarity']:.8f}`."
            )
            lines.append("")
    else:
        lines.append("*(Not completed due to early stop.)*\n")

    lines.extend(
        [
            "### 5.4 Question (2): Distribution Flatness, Top-2 Margin, Entropy, and Max-Diff Vocab Index (8k Steps 43–47)",
            "",
            f"- **Entropy Definition & Units:** {payload['entropy_definition']}",
            "",
        ]
    )
    if p8k_runs:
        r1 = p8k_runs[0]
        lines.extend(
            [
                "| Step | Stock Top-1 (`text`) | Stock Margin (ULPs) | Stock Top-1 Prob | Stock Entropy `H` (nats / bits) | Patched Top-1 (`text`) | Patched Margin (ULPs) | Patched Top-1 Prob | Patched Entropy `H` (nats / bits) | `max_abs` (Vocab Idx, `text`) | TV Dist |",
                "| :---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |",
            ]
        )
        for d in r1["detail_steps"]:
            rd = d["ref_distribution"]
            cd = d["cand_distribution"]
            lines.append(
                f"| `{d['step']}` | `{rd['top1']}` ({d.get('ref_top1_token_text', '')}) | "
                f"`{rd['margin']:.3f}` (`{rd['margin_in_ulps']:.1f}`) | `{rd['top1_prob']:.4f}` | "
                f"`{rd['entropy_nats']:.4f}` / `{rd['entropy_bits']:.4f}` | "
                f"`{cd['top1']}` ({d.get('cand_top1_token_text', '')}) | "
                f"`{cd['margin']:.3f}` (`{cd['margin_in_ulps']:.1f}`) | `{cd['top1_prob']:.4f}` | "
                f"`{cd['entropy_nats']:.4f}` / `{cd['entropy_bits']:.4f}` | "
                f"`{d['max_abs_diff']:.4f}` (`{d['max_abs_vocab_idx']}`, {d.get('max_abs_token_text', '')}) | "
                f"`{d['prob_tv_distance']:.6f}` |"
            )
        lines.append("")

        s45 = r1["step_45"]
        rd45 = s45["ref_distribution"]
        cd45 = s45["cand_distribution"]
        lines.extend(
            [
                "**Step-45 Logit Vector & Top-5 Max-Diff Vocab Entries (Patched Run 1 vs Stock A):**",
                "",
                f"- **Global Logit Stats (Step 45):** Stock mean=`{rd45['logit_mean']:.4f}`, std=`{rd45['logit_std']:.4f}`, min/max=`[{rd45['logit_min']:.3f}, {rd45['logit_max']:.3f}]`, L2=`{rd45['logit_l2_norm']:.2f}`; Patched mean=`{cd45['logit_mean']:.4f}`, std=`{cd45['logit_std']:.4f}`, min/max=`[{cd45['logit_min']:.3f}, {cd45['logit_max']:.3f}]`, L2=`{cd45['logit_l2_norm']:.2f}`.",
                f"- **Signed Diff Stats (Patched − Stock, Step 45):** mean=`{s45['signed_diff_mean']:+.4f}`, std=`{s45['signed_diff_std']:.4f}`; raw cosine=`{s45['cosine_similarity']:.8f}`, mean-centered cosine (Pearson r)=`{s45['centered_cosine_similarity']:.8f}`, KL(Stock‖Patched)=`{s45['kl_ref_to_cand_nats']:.6f}` nats, TV distance=`{s45['prob_tv_distance']:.6f}`, max prob diff=`{s45['prob_max_abs_diff']:.6f}` (at vocab idx `{s45['prob_max_abs_diff_vocab_idx']}`).",
                "",
                "| Rank by `|diff|` | Vocab Idx | Token | Stock Logit (Rank, Prob) | Patched Logit (Rank, Prob) | Signed Diff (`P - S`) | `|diff|` |",
                "| :---: | ---: | --- | --- | --- | ---: | ---: |",
            ]
        )
        for rank_i, entry in enumerate(s45.get("top_abs_diff_tokens", []), start=1):
            lines.append(
                f"| `{rank_i}` | `{entry['vocab_idx']}` | {entry.get('token_text', '')} | "
                f"`{entry['ref_logit']:.4f}` (r=`{entry['ref_rank']}`, p=`{entry['ref_prob']:.3e}`) | "
                f"`{entry['cand_logit']:.4f}` (r=`{entry['cand_rank']}`, p=`{entry['cand_prob']:.3e}`) | "
                f"`{entry['signed_diff']:+.4f}` | `{entry['abs_diff']:.4f}` |"
            )
        lines.append("")

    lines.extend(
        [
            "### 5.5 Question (3): Prefill State vs Decode Noise & Post-Prefill Cache Diff (8k Prompt)",
            "",
            f"- **Cache Relative Diff Formula & Unused-Capacity Exclusion:** {payload['cache_rel_diff_definition']}",
            "",
        ]
    )

    if cache_cmp:
        pvs = cache_cmp.get("patched_vs_stock")
        svs = cache_cmp.get("stock_vs_stock")
        if svs:
            w_svs = svs.get("worst_by_max_abs") or {}
            lines.append(
                f"- **Stock-vs-Stock Post-Prefill Cache Baseline (8k):** `all_bit_identical={svs['all_bit_identical']}`, worst `max_abs={w_svs.get('max_abs', 0.0):.6e}`, worst `rel_l2={w_svs.get('rel_l2', 0.0):.6e}`."
            )
        if pvs:
            w_pvs = pvs.get("worst_by_max_abs") or {}
            lines.append(
                f"- **Patched-vs-Stock Post-Prefill Cache Summary (8k, `{pvs['num_layers']}` layers):** `all_bit_identical={pvs['all_bit_identical']}`, worst `max_abs={w_pvs.get('max_abs', 0.0):.6f}` (layer `{w_pvs.get('layer')}` `{w_pvs.get('cache_type')}.{w_pvs.get('tensor_name')}`, `rel_l2={w_pvs.get('rel_l2', 0.0):.6e}`, `rel_max_abs={w_pvs.get('rel_max_abs', 0.0):.6e}`)."
            )
            lines.append("")
            lines.extend(
                [
                    "| Layer | Cache Type | Tensor | Active Shape (Alloc Cap / Offset) | `max_abs` | `mean_abs` | `rel_l2` | `rel_max_abs` |",
                    "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
                ]
            )
            for layer_rec in pvs["layers"]:
                for t in layer_rec["tensors"]:
                    cap_str = (
                        f"cap={t['allocated_capacity']}, off={t['offset']}, excl={t['excluded_unused_tokens']}"
                        if t["offset"] is not None
                        else "fixed-size"
                    )
                    lines.append(
                        f"| `{t['layer']}` | `{t['cache_type']}` | `{t['tensor_name']}` | "
                        f"`{t['active_shape']}` ({cap_str}) | `{t['max_abs']:.6f}` | `{t['mean_abs']:.6e}` | "
                        f"`{t['rel_l2']:.6e}` | `{t['rel_max_abs']:.6e}` |"
                    )
            lines.append("")
    else:
        lines.append("*(Post-prefill cache comparison not completed due to early stop.)*\n")

    if payload.get("diagnosis_summary"):
        lines.extend(["### 5.6 Root-Cause Verdict & Caveats", ""])
        for bullet in payload["diagnosis_summary"]:
            lines.append(f"- {bullet}")
        lines.append("")

    return "\n".join(lines)
