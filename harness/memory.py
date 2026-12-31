"""Memory pressure, swap usage, and heavy process probing for kernel-lang benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import heapq
import math
import re
import subprocess
from typing import Any

MEMORY_METHOD = "memory_pressure+sysctl_vm_swapusage"
MEMORY_PRESSURE_LEVELS = frozenset({"normal", "warn", "critical", "unknown"})
MEMORY_PRESSURE_SOURCES = frozenset({"memory_pressure", "vm_stat", "mock", "unknown"})
DEFAULT_SWAP_GROWTH_THRESHOLD_MB: float = 64.0

_MEMORY_PRESSURE_RE = re.compile(
    r"System-wide memory free percentage:\s*([+-]?\d+(?:\.\d+)?)\s*%"
)
_VM_STAT_LINE_RE = re.compile(r'^\s*"?([^":]+?)"?\s*:\s*(\d+)\.?\s*$')
_SWAP_FIELD_RE = re.compile(
    r"\b(total|used|free)\s*=\s*([+-]?\d+(?:\.\d+)?)\s*([A-Za-z]+)\b"
)

_UNIT_TO_MB: dict[str, float] = {
    "B": 1.0 / (1024.0 * 1024.0),
    "K": 1.0 / 1024.0,
    "M": 1.0,
    "G": 1024.0,
    "T": 1024.0 * 1024.0,
}


@dataclass(frozen=True)
class MemorySnapshot:
    """Single point-in-time macOS memory pressure and swap snapshot."""

    memory_pressure_free_pct: float | None
    memory_pressure_level: str
    swap_total_mb: float
    swap_used_mb: float
    swap_free_mb: float
    timestamp_utc: str
    pressure_source: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def classify_memory_pressure(free_pct: float | None) -> str:
    """Classify memory pressure level from system-wide free memory percentage."""
    if free_pct is None:
        return "unknown"
    if isinstance(free_pct, bool) or not isinstance(free_pct, (int, float)):
        raise ValueError(f"free_pct must be a number or None, got {free_pct!r}")
    val = float(free_pct)
    if not math.isfinite(val) or val < 0.0 or val > 100.0:
        raise ValueError(f"free_pct must be finite and in [0, 100], got {free_pct!r}")
    if val >= 30.0:
        return "normal"
    if val >= 15.0:
        return "warn"
    return "critical"


def parse_memory_pressure_output(text: str) -> float:
    """Parse macOS `memory_pressure -Q` stdout into free memory percentage."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("memory_pressure output must be a non-empty string")
    match = _MEMORY_PRESSURE_RE.search(text)
    if match is None:
        raise ValueError(
            f"Malformed memory_pressure output (missing free percentage): {text!r}"
        )
    pct = float(match.group(1))
    if not math.isfinite(pct) or pct < 0.0 or pct > 100.0:
        raise ValueError(f"Parsed memory_pressure percentage out of [0, 100]: {pct!r}")
    return pct


def parse_vm_stat_free_pct(text: str) -> float:
    """Compute approximate available memory % (free+inactive+purgeable+speculative) from `vm_stat`."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("vm_stat output must be a non-empty string")

    counts: dict[str, int] = {}
    for line in text.splitlines():
        match = _VM_STAT_LINE_RE.match(line)
        if match is not None:
            key = match.group(1).strip()
            counts[key] = int(match.group(2))

    if "Pages free" not in counts:
        raise ValueError("Malformed vm_stat output: missing 'Pages free' counter")

    free_pages = counts["Pages free"]
    active_pages = counts.get("Pages active", 0)
    inactive_pages = counts.get("Pages inactive", 0)
    speculative_pages = counts.get("Pages speculative", 0)
    wired_pages = counts.get("Pages wired down", 0)
    purgeable_pages = counts.get("Pages purgeable", 0)
    throttled_pages = counts.get("Pages throttled", 0)
    compressor_pages = counts.get("Pages occupied by compressor", 0)

    total_pages = (
        free_pages
        + active_pages
        + inactive_pages
        + speculative_pages
        + wired_pages
        + throttled_pages
        + compressor_pages
    )
    if total_pages <= 0:
        raise ValueError("Malformed vm_stat output: total accounted pages must be > 0")

    available_pages = free_pages + inactive_pages + purgeable_pages + speculative_pages
    pct = (available_pages / float(total_pages)) * 100.0
    return min(100.0, max(0.0, pct))


def parse_swapusage_output(text: str) -> tuple[float, float, float]:
    """Parse `sysctl vm.swapusage` stdout into (total_mb, used_mb, free_mb)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("sysctl vm.swapusage output must be a non-empty string")

    values: dict[str, float] = {}
    for match in _SWAP_FIELD_RE.finditer(text):
        key = match.group(1)
        raw_num = float(match.group(2))
        unit = match.group(3).upper()

        if key in values:
            raise ValueError(f"Duplicate swapusage field {key!r} in output: {text!r}")
        if unit not in _UNIT_TO_MB:
            raise ValueError(
                f"Unsupported swapusage unit {match.group(3)!r} for {key!r}; "
                f"expected one of {sorted(_UNIT_TO_MB)}"
            )
        if not math.isfinite(raw_num) or raw_num < 0.0:
            raise ValueError(f"Invalid swapusage value for {key!r}: {raw_num!r}")

        values[key] = raw_num * _UNIT_TO_MB[unit]

    missing = [k for k in ("total", "used", "free") if k not in values]
    if missing:
        raise ValueError(
            f"Malformed sysctl vm.swapusage output (missing {missing}): {text!r}"
        )

    return (values["total"], values["used"], values["free"])


def parse_heavy_processes_output(text: str, top_n: int = 10) -> list[dict[str, Any]]:
    """Parse `ps -amcwwwxo pid,rss,comm` output into top_n rows sorted by RSS descending."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise ValueError(f"top_n must be an integer >= 0, got {top_n!r}")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("ps output must be a non-empty string")

    non_empty = [line for line in text.splitlines() if line.strip()]
    header_tokens = [tok.upper() for tok in non_empty[0].strip().split()]
    if header_tokens != ["PID", "RSS", "COMM"]:
        raise ValueError(
            f"Malformed ps header: expected 'PID RSS COMM', got {non_empty[0]!r}"
        )

    rows: list[dict[str, Any]] = []
    for line in non_empty[1:]:
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            raise ValueError(f"Malformed ps row (expected 3 columns): {line!r}")
        pid_str, rss_str, comm_raw = parts
        try:
            pid = int(pid_str)
            rss_kb = int(rss_str)
        except ValueError as exc:
            raise ValueError(f"Non-integer PID/RSS in ps row: {line!r}") from exc
        if pid < 0 or rss_kb < 0:
            raise ValueError(f"Negative PID/RSS in ps row: {line!r}")
        comm = comm_raw.strip()
        if not comm:
            raise ValueError(f"Empty process name in ps row: {line!r}")
        rows.append(
            {
                "pid": pid,
                "rss_mb": rss_kb / 1024.0,
                "comm": comm,
            }
        )

    return heapq.nsmallest(top_n, rows, key=lambda r: (-r["rss_mb"], r["pid"]))


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except OSError as exc:
        raise RuntimeError(f"Failed to execute {cmd[0]!r}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Command {cmd!r} timed out after {timeout}s") from exc


def probe_memory() -> MemorySnapshot:
    """Probe live macOS memory pressure (`memory_pressure -Q`, fallback `vm_stat`) and swap."""
    swap_proc = _run_cmd(["sysctl", "vm.swapusage"])
    if swap_proc.returncode != 0:
        stderr = (swap_proc.stderr or "").strip()
        raise RuntimeError(
            f"sysctl vm.swapusage failed with code {swap_proc.returncode}: {stderr or '<no stderr>'}"
        )
    try:
        swap_total_mb, swap_used_mb, swap_free_mb = parse_swapusage_output(swap_proc.stdout)
    except ValueError as exc:
        raise RuntimeError(f"Failed to parse sysctl vm.swapusage: {exc}") from exc

    free_pct: float | None = None
    pressure_source = "unknown"

    try:
        mp_proc = _run_cmd(["memory_pressure", "-Q"])
        if mp_proc.returncode == 0:
            free_pct = parse_memory_pressure_output(mp_proc.stdout)
            pressure_source = "memory_pressure"
    except (RuntimeError, ValueError):
        free_pct = None

    if free_pct is None:
        try:
            vm_proc = _run_cmd(["vm_stat"])
            if vm_proc.returncode == 0:
                free_pct = parse_vm_stat_free_pct(vm_proc.stdout)
                pressure_source = "vm_stat"
        except (RuntimeError, ValueError):
            free_pct = None
            pressure_source = "unknown"

    return MemorySnapshot(
        memory_pressure_free_pct=free_pct,
        memory_pressure_level=classify_memory_pressure(free_pct),
        swap_total_mb=swap_total_mb,
        swap_used_mb=swap_used_mb,
        swap_free_mb=swap_free_mb,
        timestamp_utc=_utc_now_iso(),
        pressure_source=pressure_source,
    )


def snapshot_heavy_processes(top_n: int = 10) -> list[dict[str, Any]]:
    """Capture top_n resident-memory processes via read-only `ps` without affecting running apps."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise ValueError(f"top_n must be an integer >= 0, got {top_n!r}")

    proc = _run_cmd(["ps", "-amcwwwxo", "pid,rss,comm"])
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        raise RuntimeError(
            f"ps command failed with code {proc.returncode}: {stderr or '<no stderr>'}"
        )
    try:
        return parse_heavy_processes_output(proc.stdout, top_n=top_n)
    except ValueError as exc:
        raise RuntimeError(f"Failed to parse ps output: {exc}") from exc


def is_critical_memory_pressure(snapshot: MemorySnapshot) -> bool:
    """Return True when snapshot indicates critical system-wide memory pressure."""
    if not isinstance(snapshot, MemorySnapshot):
        raise TypeError(f"snapshot must be a MemorySnapshot, got {type(snapshot).__name__}")
    return snapshot.memory_pressure_level == "critical"


def swap_grew(
    before: MemorySnapshot,
    after: MemorySnapshot,
    threshold_mb: float = DEFAULT_SWAP_GROWTH_THRESHOLD_MB,
) -> bool:
    """Return True when swap_used_mb growth strictly exceeds threshold_mb."""
    if not isinstance(before, MemorySnapshot):
        raise TypeError(f"before must be a MemorySnapshot, got {type(before).__name__}")
    if not isinstance(after, MemorySnapshot):
        raise TypeError(f"after must be a MemorySnapshot, got {type(after).__name__}")
    if (
        isinstance(threshold_mb, bool)
        or not isinstance(threshold_mb, (int, float))
        or not math.isfinite(float(threshold_mb))
        or float(threshold_mb) < 0.0
    ):
        raise ValueError(f"threshold_mb must be a finite number >= 0.0, got {threshold_mb!r}")
    return (after.swap_used_mb - before.swap_used_mb) > float(threshold_mb)
