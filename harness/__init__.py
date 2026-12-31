"""kernel-lang v0.1 benchmark harness package."""

from harness.bench import (
    collect_versions,
    get_git_commit,
    load_machine_info,
    run_abba_benchmark,
)
from harness.contract import (
    CONTRACT_VERSION,
    load_and_validate_contract,
    validate_benchmark_result,
)
from harness.report import render_markdown, write_report
from harness.stats import (
    compute_paired_stats,
    fmt_trunc,
    student_t_crit_95,
    summarize_series,
)
from harness.thermal import (
    THERMAL_DISCLOSURE,
    THERMAL_ORDER,
    ThermalReading,
    is_throttled,
    max_thermal_state,
    probe_thermal,
)

__all__ = [
    "CONTRACT_VERSION",
    "THERMAL_DISCLOSURE",
    "THERMAL_ORDER",
    "ThermalReading",
    "collect_versions",
    "compute_paired_stats",
    "fmt_trunc",
    "get_git_commit",
    "is_throttled",
    "load_and_validate_contract",
    "load_machine_info",
    "max_thermal_state",
    "probe_thermal",
    "render_markdown",
    "run_abba_benchmark",
    "student_t_crit_95",
    "summarize_series",
    "validate_benchmark_result",
    "write_report",
]
