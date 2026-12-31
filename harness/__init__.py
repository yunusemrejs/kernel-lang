"""kernel-lang v0.2 benchmark harness package."""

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
    validate_memory_report,
)
from harness.memory import (
    DEFAULT_SWAP_GROWTH_THRESHOLD_MB,
    MEMORY_METHOD,
    MEMORY_PRESSURE_LEVELS,
    MEMORY_PRESSURE_SOURCES,
    MemorySnapshot,
    classify_memory_pressure,
    is_critical_memory_pressure,
    parse_heavy_processes_output,
    parse_memory_pressure_output,
    parse_swapusage_output,
    parse_vm_stat_free_pct,
    probe_memory,
    snapshot_heavy_processes,
    swap_grew,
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
    "DEFAULT_SWAP_GROWTH_THRESHOLD_MB",
    "MEMORY_METHOD",
    "MEMORY_PRESSURE_LEVELS",
    "MEMORY_PRESSURE_SOURCES",
    "MemorySnapshot",
    "THERMAL_DISCLOSURE",
    "THERMAL_ORDER",
    "ThermalReading",
    "classify_memory_pressure",
    "collect_versions",
    "compute_paired_stats",
    "fmt_trunc",
    "get_git_commit",
    "is_critical_memory_pressure",
    "is_throttled",
    "load_and_validate_contract",
    "load_machine_info",
    "max_thermal_state",
    "parse_heavy_processes_output",
    "parse_memory_pressure_output",
    "parse_swapusage_output",
    "parse_vm_stat_free_pct",
    "probe_memory",
    "probe_thermal",
    "render_markdown",
    "run_abba_benchmark",
    "snapshot_heavy_processes",
    "student_t_crit_95",
    "summarize_series",
    "swap_grew",
    "validate_benchmark_result",
    "validate_memory_report",
    "write_report",
]
