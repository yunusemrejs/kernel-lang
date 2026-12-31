"""Aggregate verbatim M2 / Post-M3 eval JSONL log into summary.json and summary.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.m2_tasks import (
    M1_SUBSET_IDS,
    POST_M3_DEFERRED_REASONS,
    POST_M3_NEW_IDS,
    POST_M3_SUBSET_IDS,
    load_prereg,
)
from harness.bench import collect_versions, get_git_commit, load_machine_info
from harness.stats import fmt_trunc
from harness.thermal import THERMAL_DISCLOSURE

RESULTS_DIR = REPO_ROOT / "results" / "m2"
ARMS = ("kernel_lang", "mlx_metal_kernel_raw_msl")


def _load_log(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sum_optional(vals: list[int | None]) -> int | None:
    if not vals or any(v is None for v in vals):
        return None
    return int(sum(int(v) for v in vals if v is not None))


def _mean_optional(vals: list[float | int | None]) -> float | None:
    valid = [float(v) for v in vals if v is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


def _summarize_last_failure(attempt: dict[str, Any]) -> str:
    if not attempt.get("compile_passed"):
        diag = attempt.get("compiler_diagnostics_json") or {}
        if "compile_diagnostics" in diag and diag["compile_diagnostics"]:
            ds = diag["compile_diagnostics"].get("diagnostics") or []
            if ds:
                return f"compile error {ds[0].get('code')}: {ds[0].get('message')}"
        if diag.get("metal_jit_checks"):
            for mjc in diag["metal_jit_checks"]:
                if not mjc.get("ok"):
                    return f"metal jit error ({mjc.get('dtype')}): {mjc.get('error')}"
        return f"compile error: {diag.get('error') or diag.get('per_dtype_compile') or 'unknown'}"
    if not attempt.get("correctness_passed"):
        cr = attempt.get("correctness_report") or {}
        for chk in cr.get("checks", []):
            if not chk.get("passed"):
                return f"correctness fail ({chk.get('dtype')} {chk.get('shape')} {chk.get('case')}): {chk.get('reason')}"
        return "correctness failed"
    if not attempt.get("perf_passed"):
        pe = (attempt.get("benchmark_result_json") or {}).get("perf_evaluation") or {}
        reasons = []
        for c in pe.get("checks", []):
            if not c.get("passed"):
                reasons.append(f"{c.get('dtype')} {c.get('shape')}: {'; '.join(c.get('reasons') or [str(c.get('reason'))])}")
        return "perf fail: " + "; ".join(reasons)
    return ""


def _aggregate_subset(
    by_arm_task: dict[tuple[str, str], list[dict[str, Any]]],
    tasks_by_id: dict[str, dict[str, Any]],
    task_ids: Sequence[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    arm_summaries: dict[str, Any] = {}
    per_task_records: list[dict[str, Any]] = []
    any_swap_flagged = False
    all_thermal_states: set[str] = set()
    total_discarded_thermal = 0
    total_discarded_swap = 0

    for arm in ARMS:
        n_tasks = len(task_ids)
        first_try_compile = 0
        compile_pass3 = 0
        corr_pass1 = 0
        corr_pass3 = 0
        perf_pass1 = 0
        perf_pass3 = 0
        full_pass1 = 0
        full_pass3 = 0
        iters_to_pass_list: list[int] = []
        corr_iters_to_pass_list: list[int] = []
        in_toks_all: list[int | None] = []
        out_toks_all: list[int | None] = []
        tot_toks_all: list[int | None] = []
        task_breakdown: list[dict[str, Any]] = []
        total_attempts = 0
        total_agy_tools_attempted = 0

        for tid in task_ids:
            attempts = by_arm_task.get((arm, tid), [])
            total_attempts += len(attempts)
            a1 = attempts[0] if attempts else None

            c1 = bool(a1 and a1.get("compile_passed"))
            c3 = any(bool(a.get("compile_passed")) for a in attempts)
            k1 = bool(a1 and a1.get("correctness_passed"))
            k3 = any(bool(a.get("correctness_passed")) for a in attempts)
            p1 = bool(a1 and a1.get("perf_passed"))
            p3 = any(bool(a.get("perf_passed")) for a in attempts)
            f1 = c1 and k1 and p1
            f3 = any(bool(a.get("compile_passed") and a.get("correctness_passed") and a.get("perf_passed")) for a in attempts)

            first_try_compile += int(c1)
            compile_pass3 += int(c3)
            corr_pass1 += int(k1)
            corr_pass3 += int(k3)
            perf_pass1 += int(p1)
            perf_pass3 += int(p3)
            full_pass1 += int(f1)
            full_pass3 += int(f3)

            itp: int | None = None
            corr_itp: int | None = None
            best_bench_attempt: dict[str, Any] | None = None
            for a in attempts:
                total_agy_tools_attempted += len(a.get("agy_tool_calls_observed") or [])
                in_toks_all.append(a.get("input_tokens"))
                out_toks_all.append(a.get("output_tokens"))
                tot_toks_all.append(a.get("total_tokens"))
                if a.get("benchmark_result_json"):
                    best_bench_attempt = a
                    for b in a["benchmark_result_json"].get("benchmarks", []):
                        if b.get("swap_growth_flagged"):
                            any_swap_flagged = True
                        br = b["bench_result"]
                        all_thermal_states.add(br["thermal_report"]["max_observed_state"])
                        total_discarded_thermal += len(br["thermal_report"]["discarded_throttled_runs"])
                        total_discarded_swap += len(br["memory_report"]["discarded_swap_runs"])
                if corr_itp is None and a.get("compile_passed") and a.get("correctness_passed"):
                    corr_itp = int(a["attempt_index"])
                if itp is None and a.get("compile_passed") and a.get("correctness_passed") and a.get("perf_passed"):
                    itp = int(a["attempt_index"])

            if itp is not None:
                iters_to_pass_list.append(itp)
            if corr_itp is not None:
                corr_iters_to_pass_list.append(corr_itp)

            t_in = _sum_optional([a.get("input_tokens") for a in attempts])
            t_out = _sum_optional([a.get("output_tokens") for a in attempts])
            t_tot = _sum_optional([a.get("total_tokens") for a in attempts])

            rec = {
                "arm": arm,
                "task_id": tid,
                "task_name": tasks_by_id[tid]["name"],
                "category": tasks_by_id[tid]["category"],
                "attempts_used": len(attempts),
                "compile_pass1": c1,
                "compile_pass3": c3,
                "correctness_pass1": k1,
                "correctness_pass3": k3,
                "perf_pass1": p1,
                "perf_pass3": p3,
                "full_pass1": f1,
                "full_pass3": f3,
                "iterations_to_pass": itp,
                "correctness_iterations_to_pass": corr_itp,
                "input_tokens": t_in,
                "output_tokens": t_out,
                "total_tokens": t_tot,
                "best_benchmark_attempt_index": best_bench_attempt["attempt_index"] if best_bench_attempt else None,
                "benchmarks": (best_bench_attempt.get("benchmark_result_json") or {}).get("benchmarks", [])
                if best_bench_attempt
                else [],
                "last_failure_summary": _summarize_last_failure(attempts[-1]) if (attempts and itp is None) else None,
            }
            task_breakdown.append(rec)
            per_task_records.append(rec)

        arm_summaries[arm] = {
            "tasks_evaluated": n_tasks,
            "total_attempts_used": total_attempts,
            "first_try_compile_count": first_try_compile,
            "first_try_compile_rate": first_try_compile / n_tasks if n_tasks else 0.0,
            "compile_pass3_count": compile_pass3,
            "compile_pass3_rate": compile_pass3 / n_tasks if n_tasks else 0.0,
            "correctness_pass1_count": corr_pass1,
            "correctness_pass1_rate": corr_pass1 / n_tasks if n_tasks else 0.0,
            "correctness_pass3_count": corr_pass3,
            "correctness_pass3_rate": corr_pass3 / n_tasks if n_tasks else 0.0,
            "perf_pass1_count": perf_pass1,
            "perf_pass1_rate": perf_pass1 / n_tasks if n_tasks else 0.0,
            "perf_pass3_count": perf_pass3,
            "perf_pass3_rate": perf_pass3 / n_tasks if n_tasks else 0.0,
            "full_pass1_count": full_pass1,
            "full_pass1_rate": full_pass1 / n_tasks if n_tasks else 0.0,
            "full_pass3_count": full_pass3,
            "full_pass3_rate": full_pass3 / n_tasks if n_tasks else 0.0,
            "mean_iterations_to_pass": _mean_optional(iters_to_pass_list),
            "mean_correctness_iterations_to_pass": _mean_optional(corr_iters_to_pass_list),
            "iterations_to_pass_by_task": {r["task_id"]: r["iterations_to_pass"] for r in task_breakdown},
            "input_tokens_total": _sum_optional(in_toks_all),
            "output_tokens_total": _sum_optional(out_toks_all),
            "total_tokens_total": _sum_optional(tot_toks_all),
            "agy_tool_calls_observed_total": total_agy_tools_attempted,
            "tasks": task_breakdown,
        }

    gate_stats = {
        "any_swap_flagged": any_swap_flagged,
        "all_thermal_states": sorted(all_thermal_states),
        "total_discarded_thermal": total_discarded_thermal,
        "total_discarded_swap": total_discarded_swap,
    }
    return arm_summaries, per_task_records, gate_stats


def build_summary(
    results_dir: Path = RESULTS_DIR,
    *,
    suite: str = "m1",
) -> dict[str, Any]:
    prereg = load_prereg()
    parity = json.loads((results_dir / "doc_parity.json").read_text(encoding="utf-8"))
    rows = _load_log(results_dir / "eval_log.jsonl")

    tasks_all = prereg["tasks"]
    tasks_by_id = {t["id"]: t for t in tasks_all}
    evaluated_ids = list(POST_M3_SUBSET_IDS if suite == "post_m3" else M1_SUBSET_IDS)
    deferred_tasks = [
        {
            "id": t["id"],
            "name": t["name"],
            "category": t["category"],
            "dtypes": t["dtypes"],
            "reason": POST_M3_DEFERRED_REASONS.get(t["id"], "Deferred (post-M3)"),
        }
        for t in tasks_all
        if t["id"] not in evaluated_ids
    ]

    by_arm_task: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by_arm_task.setdefault((r["arm"], r["task_id"]), []).append(r)
    for k in by_arm_task:
        by_arm_task[k].sort(key=lambda r: int(r["attempt_index"]))

    arm_summaries, per_task_records, gate_stats = _aggregate_subset(by_arm_task, tasks_by_id, evaluated_ids)

    subsets: dict[str, Any] = {}
    if suite == "post_m3":
        s_t01_t06, r_t01_t06, _ = _aggregate_subset(by_arm_task, tasks_by_id, M1_SUBSET_IDS)
        s_t07_t13, r_t07_t13, _ = _aggregate_subset(by_arm_task, tasks_by_id, POST_M3_NEW_IDS)
        subsets["T01_T06"] = {"task_ids": list(M1_SUBSET_IDS), "arms": s_t01_t06, "per_task_records": r_t01_t06}
        subsets["T07_T13"] = {"task_ids": list(POST_M3_NEW_IDS), "arms": s_t07_t13, "per_task_records": r_t07_t13}

    status = "POST-M3 (PARTIAL: 13/20 EXPRESSIBLE)" if suite == "post_m3" else "PARTIAL"
    scope_note = (
        "POST-M3 evaluation run (separate from the committed M1/M2 PARTIAL run at commit 06faba1 in results/m2/): "
        "re-runs T01-T06 on the M3 compiler with rank polymorphism plus all 7 newly expressible tasks T07-T13 "
        "(softmax, norms, RoPE). Tasks T14-T20 remain deferred (quantized bitwise unpack, FlashAttention, GEMM MMA, MoE gather)."
        if suite == "post_m3"
        else "PARTIAL evaluation: only the 6 M1-expressible elementwise and reduction tasks "
        "(T01-T06) were run against the committed M1 kernel-lang compiler on branch main. "
        "Tasks T07-T20 are deferred until after M3."
    )

    return {
        "suite": suite,
        "status": status,
        "scope_note": scope_note,
        "preregistration_version": prereg["preregistration_version"],
        "model_id": prereg["protocol"]["authoring_model"]["primary_model"],
        "runner": prereg["protocol"]["authoring_model"]["runner"],
        "git_commit": get_git_commit(),
        "versions": collect_versions(),
        "machine": load_machine_info(),
        "doc_parity": parity,
        "thermal_gating": {
            "method": "ProcessInfo.thermalState",
            "powermetrics_available": False,
            "gpu_freq_gating": "unavailable_no_sudo",
            "disclosure": THERMAL_DISCLOSURE,
            "observed_max_states": gate_stats["all_thermal_states"],
            "total_discarded_throttled_runs": gate_stats["total_discarded_thermal"],
        },
        "memory_gating": {
            "method": "memory_pressure -Q + sysctl vm.swapusage",
            "swap_growth_threshold_mb": 64.0,
            "any_swap_growth_over_64mb_flagged": gate_stats["any_swap_flagged"],
            "total_discarded_swap_runs": gate_stats["total_discarded_swap"],
        },
        "evaluated_tasks": evaluated_ids,
        "deferred_tasks": deferred_tasks,
        "arms": arm_summaries,
        "subsets": subsets,
        "per_task_records": per_task_records,
    }


def _render_arm_summary_table(label: str, task_range: str, arms: dict[str, Any]) -> list[str]:
    a_kl = arms["kernel_lang"]
    a_msl = arms["mlx_metal_kernel_raw_msl"]

    def _pct(x: float) -> str:
        return f"{fmt_trunc(x * 100.0, 2)}%"

    def _opt_int(x: int | None) -> str:
        return "null" if x is None else f"{x:,}"

    def _opt_float(x: float | None) -> str:
        return "null" if x is None else fmt_trunc(x, 2)

    return [
        f"## Per-Arm Summary — {label}",
        "",
        "| Metric | `kernel_lang` | `mlx_metal_kernel_raw_msl` |",
        "| --- | ---: | ---: |",
        f"| Tasks Evaluated | `{a_kl['tasks_evaluated']}` (`{task_range}`) | `{a_msl['tasks_evaluated']}` (`{task_range}`) |",
        f"| First-Try Compile Rate (`compile pass@1`) | `{a_kl['first_try_compile_count']}/{a_kl['tasks_evaluated']}` (`{_pct(a_kl['first_try_compile_rate'])}`) | `{a_msl['first_try_compile_count']}/{a_msl['tasks_evaluated']}` (`{_pct(a_msl['first_try_compile_rate'])}`) |",
        f"| Compile `pass@3` | `{a_kl['compile_pass3_count']}/{a_kl['tasks_evaluated']}` (`{_pct(a_kl['compile_pass3_rate'])}`) | `{a_msl['compile_pass3_count']}/{a_msl['tasks_evaluated']}` (`{_pct(a_msl['compile_pass3_rate'])}`) |",
        f"| Correctness `pass@1` | `{a_kl['correctness_pass1_count']}/{a_kl['tasks_evaluated']}` (`{_pct(a_kl['correctness_pass1_rate'])}`) | `{a_msl['correctness_pass1_count']}/{a_msl['tasks_evaluated']}` (`{_pct(a_msl['correctness_pass1_rate'])}`) |",
        f"| Correctness `pass@3` | `{a_kl['correctness_pass3_count']}/{a_kl['tasks_evaluated']}` (`{_pct(a_kl['correctness_pass3_rate'])}`) | `{a_msl['correctness_pass3_count']}/{a_msl['tasks_evaluated']}` (`{_pct(a_msl['correctness_pass3_rate'])}`) |",
        f"| Perf `pass@1` (compile+corr+perf) | `{a_kl['full_pass1_count']}/{a_kl['tasks_evaluated']}` (`{_pct(a_kl['full_pass1_rate'])}`) | `{a_msl['full_pass1_count']}/{a_msl['tasks_evaluated']}` (`{_pct(a_msl['full_pass1_rate'])}`) |",
        f"| Perf `pass@3` (compile+corr+perf) | `{a_kl['full_pass3_count']}/{a_kl['tasks_evaluated']}` (`{_pct(a_kl['full_pass3_rate'])}`) | `{a_msl['full_pass3_count']}/{a_msl['tasks_evaluated']}` (`{_pct(a_msl['full_pass3_rate'])}`) |",
        f"| Mean Attempts to Pass (full pass) | `{_opt_float(a_kl['mean_iterations_to_pass'])}` | `{_opt_float(a_msl['mean_iterations_to_pass'])}` |",
        f"| Mean Attempts to Pass (correctness) | `{_opt_float(a_kl['mean_correctness_iterations_to_pass'])}` | `{_opt_float(a_msl['mean_correctness_iterations_to_pass'])}` |",
        f"| Total Attempts Executed | `{a_kl['total_attempts_used']}` | `{a_msl['total_attempts_used']}` |",
        f"| Total `input_tokens` (agy reported) | `{_opt_int(a_kl['input_tokens_total'])}` | `{_opt_int(a_msl['input_tokens_total'])}` |",
        f"| Total `output_tokens` (agy reported) | `{_opt_int(a_kl['output_tokens_total'])}` | `{_opt_int(a_msl['output_tokens_total'])}` |",
        f"| Total `total_tokens` (agy reported) | `{_opt_int(a_kl['total_tokens_total'])}` | `{_opt_int(a_msl['total_tokens_total'])}` |",
        "",
    ]


def _render_per_task_table(title: str, records: list[dict[str, Any]]) -> list[str]:
    def _opt_int(x: int | None) -> str:
        return "null" if x is None else f"{x:,}"

    lines = [
        f"## {title}",
        "",
        "| Task | Arm | Attempts | Compile@1 | Corr@1 | Corr@3 | Perf@3 | Iterations to Pass | Input Tok | Output Tok | Total Tok | Notes / Failure Reason |",
        "| --- | --- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in records:
        itp_s = "null" if r["iterations_to_pass"] is None else str(r["iterations_to_pass"])
        note = r["last_failure_summary"] or "PASS"
        lines.append(
            f"| `{r['task_id']} {r['task_name']}` | `{r['arm']}` | `{r['attempts_used']}` | "
            f"`{r['compile_pass1']}` | `{r['correctness_pass1']}` | `{r['correctness_pass3']}` | `{r['full_pass3']}` | "
            f"`{itp_s}` | `{_opt_int(r['input_tokens'])}` | `{_opt_int(r['output_tokens'])}` | `{_opt_int(r['total_tokens'])}` | {note} |"
        )
    lines.append("")
    return lines


def render_markdown(summary: dict[str, Any]) -> str:
    dp = summary["doc_parity"]
    a_kl = summary["arms"]["kernel_lang"]
    a_msl = summary["arms"]["mlx_metal_kernel_raw_msl"]
    th = summary["thermal_gating"]
    mem = summary["memory_gating"]
    is_post_m3 = summary.get("suite") == "post_m3"

    heading = (
        "# Post-M3 Evaluation Report (Separate Run — Preregistration v1.1, T01–T13)"
        if is_post_m3
        else "# M2 Evaluation Report — **PARTIAL** (M1-Expressible Subset T01–T06)"
    )

    lines = [
        heading,
        "",
        f"- **Run Label / Status:** **`{summary['status']}`** — {summary['scope_note']}",
        f"- **Preregistration:** `eval/preregistration.json` v`{summary['preregistration_version']}` (amendment v1.1; unchanged metrics and attempt budget)",
        f"- **Authoring Model / Runner:** `{summary['model_id']}` via `{summary['runner']}` (same model and same restricted compile/run tooling for both arms)",
        f"- **Git Commit (compiler under test):** `{summary['git_commit']}`",
        f"- **Doc Parity Gate (`±5.0%`):** **{'PASS' if dp['passed'] else 'FAIL'}** (words delta `{dp['deltas']['word_count_delta_pct']:.4f}%`, regex tokens `{dp['deltas']['regex_token_count_delta_pct']:.4f}%`, BPE tokens `{dp['deltas']['bpe_token_count_delta_pct']:.4f}%`) — see [`doc_parity.md`](./doc_parity.md)",
        f"- **Raw Append-Only Verbatim Log:** [`eval_log.jsonl`](./eval_log.jsonl) (zero redaction/truncation; all 13 preregistered fields per attempt)",
        "",
        "## Thermal & Memory Gating Disclosure",
        "",
        f"> {th['disclosure']}",
        "",
        f"- **Thermal Gating:** `ProcessInfo.thermalState` only (`powermetrics` GPU-frequency gating unavailable — no passwordless sudo). Observed max states: `{th['observed_max_states'] or ['none']}`; total discarded throttled trials: `{th['total_discarded_throttled_runs']}`.",
        f"- **Memory / Swap Gating:** `memory_pressure -Q` and `sysctl vm.swapusage` recorded before and after every benchmark (plus per ABBA trial). Threshold: `> 64.0 MB` swap growth flagged. Any swap growth `> 64 MB` flagged: **`{mem['any_swap_growth_over_64mb_flagged']}`** (discarded swap trials: `{mem['total_discarded_swap_runs']}`).",
        "",
        "## Tool Restriction Enforcement",
        "",
        "- Identical to the M2 run: isolated workspace `PreToolUse` hook (`matcher: \"*\"`) denies every `agy` built-in tool call during generation, and the harness invokes ONLY standardized `compile` and `run` CLI commands (`eval/m2_eval_tools.py`).",
        f"- Total `agy` tool calls attempted across runs: `kernel_lang = {a_kl['agy_tool_calls_observed_total']}`, `mlx_metal_kernel_raw_msl = {a_msl['agy_tool_calls_observed_total']}`.",
        "- Token counts (`input_tokens`, `output_tokens`, `total_tokens`) are logged verbatim from `agy --output-format stream-json` `result.usage`.",
        "",
    ]

    if is_post_m3:
        lines.extend(_render_arm_summary_table("Subset A: T01–T06 Re-run on M3 Compiler", "T01–T06", summary["subsets"]["T01_T06"]["arms"]))
        lines.extend(_render_arm_summary_table("Subset B: Newly Included Post-M3 Tasks (T07–T13)", "T07–T13", summary["subsets"]["T07_T13"]["arms"]))
        lines.extend(_render_arm_summary_table("Combined Post-M3 Expressible Suite (T01–T13)", "T01–T13", summary["arms"]))
        lines.extend(_render_per_task_table("Per-Task Outcomes — Subset A: T01–T06 (Re-run)", summary["subsets"]["T01_T06"]["per_task_records"]))
        lines.extend(_render_per_task_table("Per-Task Outcomes — Subset B: T07–T13 (Newly Included)", summary["subsets"]["T07_T13"]["per_task_records"]))
    else:
        lines.extend(_render_arm_summary_table("PARTIAL: T01–T06", "T01–T06", summary["arms"]))
        lines.extend(_render_per_task_table("Per-Task Outcomes (T01–T06)", summary["per_task_records"]))

    lines.extend(
        [
            "## Performance Stage Results (ABBA, 25 Trials, Student-t & Paired Bootstrap 95% CIs)",
            "",
            "| Task | Arm | Dtype | Shape | Arm A Ref Med (ms) | Cand Med (ms) | Paired Diff Mean (%) | Student-t 95% CI (%) | Bootstrap 95% CI (%) | Cand GB/s (BFU %) | Mem Free % (B→A) | Swap Δ (MB) | Flagged (>64MB) |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | :---: | ---: | :---: |",
        ]
    )

    for r in summary["per_task_records"]:
        for b in r["benchmarks"]:
            br = b["bench_result"]
            st = br["stats"]
            pd = st["paired_diff"]
            bt = b["bootstrap_95_ci"]
            mr = br["memory_report"]
            rf = b["roofline"]
            lines.append(
                f"| `{r['task_id']} {r['task_name']}` | `{r['arm']}` | `{b['dtype']}` | `{b['shape']}` | "
                f"`{fmt_trunc(st['arm_a']['median'], 4)}` | `{fmt_trunc(st['arm_b']['median'], 4)}` | "
                f"`{fmt_trunc(pd['pct_diff'], 4)}%` | "
                f"`[{fmt_trunc(pd['ci_95_pct_low'], 4)}%, {fmt_trunc(pd['ci_95_pct_high'], 4)}%]` | "
                f"`[{fmt_trunc(bt['pct_diff_mean_ci_95_low'], 4)}%, {fmt_trunc(bt['pct_diff_mean_ci_95_high'], 4)}%]` | "
                f"`{fmt_trunc(rf['candidate_gb_s'], 2)}` (`{fmt_trunc(rf['candidate_bfu_pct'], 2)}%`) | "
                f"`{mr['memory_pressure_free_pct_before']}%→{mr['memory_pressure_free_pct_after']}%` | "
                f"`{fmt_trunc(mr['swap_delta_mb'], 2)}` | `{b['swap_growth_flagged']}` |"
            )

    lines.extend(
        [
            "",
            "## Still-Deferred Tasks (T14–T20)" if is_post_m3 else "## Deferred Tasks (T07–T20 — Deferred Until After M3)",
            "",
            "| ID | Name | Category | Dtypes | Reason Deferred |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for dt in summary["deferred_tasks"]:
        lines.append(
            f"| `{dt['id']}` | `{dt['name']}` | `{dt['category']}` | `{', '.join(dt['dtypes'])}` | {dt['reason']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render M2 or Post-M3 eval summary.json and summary.md.")
    parser.add_argument("--suite", choices=["m1", "post_m3"], default="m1")
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    results_dir = (args.results_dir or ((REPO_ROOT / "results" / "m2_post_m3") if args.suite == "post_m3" else RESULTS_DIR)).resolve()
    summary = build_summary(results_dir=results_dir, suite=args.suite)
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (results_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    print(f"Wrote {results_dir / 'summary.json'} and {results_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
