"""Markdown and JSON report rendering with non-rounding truncation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harness.contract import validate_benchmark_result
from harness.memory import classify_memory_pressure
from harness.stats import fmt_trunc
from harness.thermal import THERMAL_DISCLOSURE


def _fmt_opt_pct(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return "unknown"
    return f"{fmt_trunc(value, decimals)}%"


def _render_memory_section(
    memory: dict[str, Any],
    abba_trials: list[dict[str, Any]] | None = None,
    config: dict[str, Any] | None = None,
) -> list[str]:
    discarded_swap = memory["discarded_swap_runs"]
    heavy_procs = memory["heavy_processes"]

    threshold_mb = memory.get(
        "swap_growth_threshold_mb",
        (config or {}).get("swap_growth_threshold_mb"),
    )
    threshold_str = f"`{fmt_trunc(threshold_mb, 2)}`" if threshold_mb is not None else "`n/a`"

    discard_on_crit = memory.get(
        "discard_on_critical_memory_pressure",
        (config or {}).get("discard_on_critical_memory_pressure"),
    )
    discard_on_crit_str = f"`{discard_on_crit}`" if discard_on_crit is not None else "`n/a`"

    trial_deltas = [
        float(t["swap_delta_mb"])
        for t in (abba_trials or [])
        if isinstance(t, dict) and "swap_delta_mb" in t
    ]
    max_trial_delta_str = (
        f"`{fmt_trunc(max(trial_deltas), 2)}` MB" if trial_deltas else "`n/a`"
    )

    section: list[str] = [
        "",
        "## Memory Pressure, Swap & Heavy Processes",
        "",
        f"- **Method:** `{memory['method']}`",
        f"- **Swap Growth Discard Threshold (MB):** {threshold_str}",
        f"- **Discard on Critical Memory Pressure:** {discard_on_crit_str}",
        f"- **Memory Pressure Before:** `{_fmt_opt_pct(memory['memory_pressure_free_pct_before'], 2)}` "
        f"(`{memory['memory_pressure_level_before']}`)",
        f"- **Memory Pressure After:** `{_fmt_opt_pct(memory['memory_pressure_free_pct_after'], 2)}` "
        f"(`{memory['memory_pressure_level_after']}`)",
        f"- **Swap Usage Before:** used `{fmt_trunc(memory['swap_used_mb_before'], 2)}` MB / "
        f"total `{fmt_trunc(memory['swap_total_mb_before'], 2)}` MB / "
        f"free `{fmt_trunc(memory['swap_free_mb_before'], 2)}` MB",
        f"- **Swap Usage After:** used `{fmt_trunc(memory['swap_used_mb_after'], 2)}` MB / "
        f"total `{fmt_trunc(memory['swap_total_mb_after'], 2)}` MB / "
        f"free `{fmt_trunc(memory['swap_free_mb_after'], 2)}` MB "
        f"(delta `{fmt_trunc(memory['swap_delta_mb'], 4)}` MB)",
        f"- **Max Observed Trial Swap Delta (Accepted Trials):** {max_trial_delta_str}",
        f"- **Discarded Swap / Memory Pressure Runs:** `{len(discarded_swap)}`",
    ]

    if discarded_swap:
        section.extend(
            [
                "",
                "### Discarded Swap / Memory Pressure Runs",
                "",
                "| Trial Index | Arm | Swap Before (MB) | Swap After (MB) | Delta (MB) | Mem Pressure Before | Mem Pressure After | Reason | Timestamp (UTC) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for entry in discarded_swap:
            lvl_before = entry.get(
                "memory_pressure_level_before",
                classify_memory_pressure(entry["memory_pressure_free_pct_before"]),
            )
            lvl_after = entry.get(
                "memory_pressure_level_after",
                classify_memory_pressure(entry["memory_pressure_free_pct_after"]),
            )
            section.append(
                f"| `{entry['trial_index']}` | `{entry['arm']}` | "
                f"`{fmt_trunc(entry['swap_used_mb_before'], 2)}` | "
                f"`{fmt_trunc(entry['swap_used_mb_after'], 2)}` | "
                f"`{fmt_trunc(entry['swap_delta_mb'], 4)}` | "
                f"`{_fmt_opt_pct(entry['memory_pressure_free_pct_before'], 2)}` (`{lvl_before}`) | "
                f"`{_fmt_opt_pct(entry['memory_pressure_free_pct_after'], 2)}` (`{lvl_after}`) | "
                f"`{entry['reason']}` | "
                f"`{entry['timestamp_utc']}` |"
            )

    section.extend(
        [
            "",
            "### Top Heavy Processes",
            "",
            "| PID | RSS (MB) | Process |",
            "| --- | --- | --- |",
        ]
    )
    if heavy_procs:
        for proc in heavy_procs:
            safe_comm = str(proc["comm"]).replace("|", "\\|")
            section.append(
                f"| `{proc['pid']}` | `{fmt_trunc(proc['rss_mb'], 2)}` | `{safe_comm}` |"
            )
    else:
        section.append("| _None (0 processes recorded)_ | - | - |")

    return section


def _fmt_stat_row(label: str, stat: dict[str, Any]) -> str:
    median = fmt_trunc(stat["median"], 4)
    mean = fmt_trunc(stat["mean"], 4)
    stddev = fmt_trunc(stat["stddev"], 4)
    ci_low = fmt_trunc(stat["ci_95_low"], 4)
    ci_high = fmt_trunc(stat["ci_95_high"], 4)
    pct_diff = fmt_trunc(stat["pct_diff"], 4)
    ci_method = stat["ci_method"]
    return (
        f"| {label} | {median} | {mean} | {stddev} | "
        f"[{ci_low}, {ci_high}] | {pct_diff}% | `{ci_method}` |"
    )


def render_markdown(result: dict[str, Any]) -> str:
    """Render a contract-validated benchmark result into a Markdown report."""
    validate_benchmark_result(result)

    status = "PASS" if result["pass"] else "FAIL"
    versions = result["versions"]
    machine = result["machine"]
    config = result["config"]
    arms = result["arms"]
    stats = result["stats"]
    thermal = result["thermal_report"]
    criteria = result["pass_criteria"]

    lines: list[str] = [
        f"# Benchmark Report ({status})",
        "",
        f"- **Contract Version:** `{result['contract_version']}`",
        f"- **Git Commit:** `{result['git_commit']}`",
        f"- **Overall Result:** **{status}**",
        "",
        "## Thermal Gating Disclosure",
        "",
        f"> {THERMAL_DISCLOSURE}",
        "",
        f"- **Method:** `{thermal['method']}`",
        f"- **Powermetrics Available:** `{thermal['powermetrics_available']}`",
        f"- **GPU Frequency Gating:** `{thermal['gpu_freq_gating']}`",
        f"- **Pre-Run State:** `{thermal.get('pre_run_state', 'n/a')}`",
        f"- **Post-Run State:** `{thermal.get('post_run_state', 'n/a')}`",
        f"- **Max Observed State:** `{thermal['max_observed_state']}`",
        f"- **Discarded Throttled Runs:** `{len(thermal['discarded_throttled_runs'])}`",
        "",
        "## Pinned Versions",
        "",
        "| Component | Version |",
        "| --- | --- |",
        f"| Python | `{versions['python']}` |",
        f"| MLX | `{versions['mlx']}` |",
        f"| NumPy | `{versions['numpy']}` |",
        f"| Swift | `{versions['swift']}` |",
        f"| OS | `{versions['os']}` |",
        f"| OS Build | `{versions['os_build']}` |",
        "",
        "## Machine",
        "",
        "| Property | Value |",
        "| --- | --- |",
        f"| Model Name | `{machine['model_name']}` |",
        f"| Model Identifier | `{machine['model_identifier']}` |",
        f"| Chip | `{machine['chip']}` |",
        f"| GPU Cores | `{machine['gpu_cores']}` |",
        f"| Apple GPU Family | `{machine.get('apple_gpu_family', 'n/a')}` |",
        f"| Memory (GB) | `{machine['memory_gb']}` |",
        "",
        "## Benchmark Configuration",
        "",
        "| Parameter | Value |",
        "| --- | --- |",
        f"| Interleaving | `{config['interleaving']}` |",
        f"| Warmup Iters | `{config['warmup_iters']}` |",
        f"| Trials (Target) | `{config['trials']}` |",
        f"| Inner Iters | `{config['inner_iters']}` |",
        f"| Max Allowed Thermal State | `{config['max_allowed_thermal_state']}` |",
        "",
        "## Arms",
        "",
        "| Arm | Name | Backend | Kernel ID | Shape | Dtype | Valid Trials |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    for arm_key, arm_label in (("arm_a", "Arm A"), ("arm_b", "Arm B")):
        arm = arms[arm_key]
        lines.append(
            f"| {arm_label} | `{arm['name']}` | `{arm['backend']}` | "
            f"`{arm.get('kernel_id', 'n/a')}` | `{arm.get('shape', 'n/a')}` | "
            f"`{arm.get('dtype', 'n/a')}` | `{len(arm['raw_trial_ms'])}` |"
        )

    lines.extend(
        [
            "",
            "## Statistical Summary (Truncated Toward Zero, 4 Decimals)",
            "",
            "| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |",
            "| --- | --- | --- | --- | --- | --- | --- |",
            _fmt_stat_row("Arm A", stats["arm_a"]),
            _fmt_stat_row("Arm B", stats["arm_b"]),
            _fmt_stat_row("Paired Diff (B - A)", stats["paired_diff"]),
            "",
        ]
    )

    paired = stats["paired_diff"]
    if "ci_95_pct_low" in paired and "ci_95_pct_high" in paired:
        lines.extend(
            [
                f"- **Paired Diff Median (% vs Arm A Median):** `{fmt_trunc(paired['pct_diff_median'], 4)}%`",
                f"- **Paired Diff Mean 95% CI (% vs Arm A Median):** "
                f"`[{fmt_trunc(paired['ci_95_pct_low'], 4)}%, {fmt_trunc(paired['ci_95_pct_high'], 4)}%]` "
                f"(half-width `{fmt_trunc(paired['ci_95_half_width_pct'], 4)}%`)",
                "",
            ]
        )

    lines.extend(
        [
            "## Pass / Fail Criteria",
            "",
            "| Criterion | Value |",
            "| --- | --- |",
        ]
    )
    for key, val in criteria.items():
        if isinstance(val, float):
            formatted = fmt_trunc(val, 4)
        else:
            formatted = str(val)
        lines.append(f"| `{key}` | `{formatted}` |")

    lines.extend(
        [
            "",
            "## Discarded Throttled Runs",
            "",
            "| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    discarded = thermal["discarded_throttled_runs"]
    if discarded:
        for entry in discarded:
            lines.append(
                f"| `{entry['timestamp_utc']}` | `{entry['trial_index']}` | "
                f"`{entry['arm']}` | `{entry['thermal_state']}` | "
                f"`{entry['thermal_state_before']}` | `{entry['thermal_state_after']}` | "
                f"`{entry.get('reason', 'throttled')}` |"
            )
    else:
        lines.append("| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |")

    if "memory_report" in result:
        lines.extend(
            _render_memory_section(
                result["memory_report"],
                result.get("abba_trials"),
                config,
            )
        )

    lines.append("")
    return "\n".join(lines)


def write_report(
    result: dict[str, Any],
    json_path: Path | str,
    md_path: Path | str,
) -> None:
    """Validate result and write both JSON and Markdown reports to disk."""
    validate_benchmark_result(result)

    json_file = Path(json_path)
    md_file = Path(md_path)
    json_file.parent.mkdir(parents=True, exist_ok=True)
    md_file.parent.mkdir(parents=True, exist_ok=True)

    json_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    md_file.write_text(render_markdown(result), encoding="utf-8")
