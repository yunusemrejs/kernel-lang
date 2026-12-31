"""ABBA interleaved thermally-gated benchmark runner for kernel-lang."""

from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import subprocess
import time
from typing import Any, Callable

from harness.contract import (
    CONTRACT_VERSION as _SCHEMA_CONTRACT_VERSION,
    load_and_validate_contract,
    validate_benchmark_result,
)
from harness.memory import (
    DEFAULT_SWAP_GROWTH_THRESHOLD_MB,
    MEMORY_METHOD,
    MemorySnapshot,
    is_critical_memory_pressure,
    probe_memory,
    snapshot_heavy_processes,
    swap_grew,
)
from harness.stats import compute_paired_stats
from harness.thermal import (
    THERMAL_DISCLOSURE,
    ThermalReading,
    is_throttled,
    max_thermal_state,
    probe_thermal,
)

CONTRACT_VERSION = "0.2"
assert CONTRACT_VERSION == _SCHEMA_CONTRACT_VERSION

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MACHINE_JSON = REPO_ROOT / "machine.json"
_ALLOWED_MAX_THERMAL = frozenset({"nominal", "fair"})


def _run_cmd_first_line(cmd: list[str], cwd: Path | None = None, timeout: float = 5.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    for line in (proc.stdout or "").splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def collect_versions() -> dict[str, str]:
    """Collect pinned runtime/toolchain/OS version strings."""
    py_ver = platform.python_version()

    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        mlx_ver = str(getattr(mx, "__version__", "unknown"))
    except Exception:
        mlx_ver = "unavailable"

    try:
        import numpy as np  # type: ignore[import-not-found]

        numpy_ver = str(getattr(np, "__version__", "unknown"))
    except Exception:
        numpy_ver = "unavailable"

    swift_ver = _run_cmd_first_line(["swiftc", "--version"]) or "unavailable"

    os_name = _run_cmd_first_line(["sw_vers", "-productName"])
    os_ver = _run_cmd_first_line(["sw_vers", "-productVersion"])
    os_build = _run_cmd_first_line(["sw_vers", "-buildVersion"])

    if os_name and os_ver:
        os_str = f"{os_name} {os_ver}"
    else:
        os_str = platform.platform()

    os_build_str = os_build or platform.version() or "unknown"

    return {
        "python": py_ver,
        "mlx": mlx_ver,
        "numpy": numpy_ver,
        "swift": swift_ver,
        "os": os_str,
        "os_build": os_build_str,
    }


def get_git_commit(repo_root: Path | None = None) -> str:
    """Return the current git HEAD commit SHA (or 7-char fallback if unavailable)."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    sha = _run_cmd_first_line(["git", "rev-parse", "HEAD"], cwd=root)
    if sha and len(sha) >= 7:
        return sha
    return "0000000"


def load_machine_info(path: Path | None = None) -> dict[str, Any]:
    """Load and validate hardware metadata from machine.json."""
    machine_path = Path(path) if path is not None else DEFAULT_MACHINE_JSON
    if not machine_path.exists():
        raise FileNotFoundError(f"machine.json not found at {machine_path}")

    data = json.loads(machine_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"machine.json root must be a JSON object, got {type(data).__name__}")

    required = ("model_name", "model_identifier", "chip", "gpu_cores", "memory_gb")
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"machine.json missing required fields: {missing}")

    return data


def _time_fn(
    fn: Callable[[], Any],
    inner_iters: int,
    sync_fn: Callable[[], Any] | None,
) -> float:
    """Execute fn inner_iters times (plus optional sync_fn) and return mean ms per iter."""
    t0 = time.perf_counter_ns()
    for _ in range(inner_iters):
        fn()
    if sync_fn is not None:
        sync_fn()
    t1 = time.perf_counter_ns()
    return (t1 - t0) / (inner_iters * 1_000_000.0)


def _validate_positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return value


def _validate_arm_meta(name: str, meta: Any) -> dict[str, Any]:
    if not isinstance(meta, dict):
        raise ValueError(f"{name} must be a dict, got {type(meta).__name__}")
    for key in ("name", "backend"):
        val = meta.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{name}.{key} must be a non-empty string, got {val!r}")
    return dict(meta)


def run_abba_benchmark(
    arm_a_fn: Callable[[], Any],
    arm_b_fn: Callable[[], Any],
    *,
    arm_a_meta: dict[str, Any],
    arm_b_meta: dict[str, Any],
    sync_fn: Callable[[], Any] | None = None,
    warmup_iters: int = 10,
    trials: int = 25,
    inner_iters: int = 20,
    max_allowed_thermal_state: str = "nominal",
    cooldown_seconds: float = 0.0,
    max_throttled_retries: int = 10,
    stop_after_first_discard: bool = False,
    probe_fn: Callable[[], ThermalReading] | None = None,
    memory_probe_fn: Callable[[], MemorySnapshot] | None = None,
    heavy_processes_fn: Callable[[], list[dict[str, Any]]] | None = None,
    max_swap_retries: int = 10,
    stop_after_first_swap_discard: bool = False,
    swap_growth_threshold_mb: float = DEFAULT_SWAP_GROWTH_THRESHOLD_MB,
    discard_on_critical_memory_pressure: bool = True,
    sleep_fn: Callable[[float], Any] | None = None,
    evaluator_fn: Callable[[dict[str, Any]], tuple[bool, dict[str, Any]]] | None = None,
    correctness_passed: bool = True,
    pass_notes: str = "",
) -> dict[str, Any]:
    """Run an ABBA-interleaved, thermally and swap-gated benchmark and validate against contract v0.2."""
    contract = load_and_validate_contract()

    warmup_iters = _validate_positive_int("warmup_iters", warmup_iters)
    trials = _validate_positive_int("trials", trials)
    inner_iters = _validate_positive_int("inner_iters", inner_iters)
    if max_allowed_thermal_state not in _ALLOWED_MAX_THERMAL:
        raise ValueError(
            f"max_allowed_thermal_state must be one of {sorted(_ALLOWED_MAX_THERMAL)}, "
            f"got {max_allowed_thermal_state!r}"
        )
    if isinstance(cooldown_seconds, bool) or not isinstance(cooldown_seconds, (int, float)) or cooldown_seconds < 0:
        raise ValueError(f"cooldown_seconds must be a number >= 0, got {cooldown_seconds!r}")
    if not isinstance(max_throttled_retries, int) or isinstance(max_throttled_retries, bool) or max_throttled_retries < 0:
        raise ValueError(
            f"max_throttled_retries must be an integer >= 0, got {max_throttled_retries!r}"
        )
    if not isinstance(max_swap_retries, int) or isinstance(max_swap_retries, bool) or max_swap_retries < 0:
        raise ValueError(
            f"max_swap_retries must be an integer >= 0, got {max_swap_retries!r}"
        )
    if (
        isinstance(swap_growth_threshold_mb, bool)
        or not isinstance(swap_growth_threshold_mb, (int, float))
        or not math.isfinite(float(swap_growth_threshold_mb))
        or float(swap_growth_threshold_mb) < 0.0
    ):
        raise ValueError(
            f"swap_growth_threshold_mb must be a finite number >= 0.0, got {swap_growth_threshold_mb!r}"
        )
    if not isinstance(discard_on_critical_memory_pressure, bool):
        raise ValueError(
            "discard_on_critical_memory_pressure must be a bool, "
            f"got {discard_on_critical_memory_pressure!r}"
        )
    swap_threshold = float(swap_growth_threshold_mb)

    a_record = _validate_arm_meta("arm_a_meta", arm_a_meta)
    b_record = _validate_arm_meta("arm_b_meta", arm_b_meta)

    probe = probe_fn if probe_fn is not None else probe_thermal
    memory_probe = memory_probe_fn if memory_probe_fn is not None else probe_memory
    heavy_probe = heavy_processes_fn if heavy_processes_fn is not None else snapshot_heavy_processes
    sleeper = sleep_fn if sleep_fn is not None else time.sleep

    # Warmup phase
    for _ in range(warmup_iters):
        arm_a_fn()
        if sync_fn is not None:
            sync_fn()
        arm_b_fn()
        if sync_fn is not None:
            sync_fn()

    pre_run_memory = memory_probe()
    heavy_processes = heavy_probe()

    arm_a_ms: list[float] = []
    arm_b_ms: list[float] = []
    abba_trials: list[dict[str, Any]] = []
    discarded_throttled_runs: list[dict[str, Any]] = []
    discarded_swap_runs: list[dict[str, Any]] = []
    observed_states: list[str] = []
    retries_used = 0
    swap_retries_used = 0

    while len(arm_a_ms) < trials:
        trial_idx = len(arm_a_ms)
        before = probe()
        observed_states.append(before.thermal_state)

        if is_throttled(before, max_allowed_thermal_state):
            discarded_throttled_runs.append(
                {
                    "trial_index": trial_idx,
                    "arm": "abba_trial",
                    "thermal_state": before.thermal_state,
                    "thermal_state_before": before.thermal_state,
                    "thermal_state_after": before.thermal_state,
                    "timestamp_utc": before.timestamp_utc,
                    "reason": "pre_trial_throttled",
                }
            )
            retries_used += 1
            if cooldown_seconds > 0.0:
                sleeper(float(cooldown_seconds))
            if stop_after_first_discard or retries_used > max_throttled_retries:
                break
            continue

        mem_before = memory_probe()

        # Exact ABBA sequence
        t_a1 = _time_fn(arm_a_fn, inner_iters, sync_fn)
        t_b1 = _time_fn(arm_b_fn, inner_iters, sync_fn)
        t_b2 = _time_fn(arm_b_fn, inner_iters, sync_fn)
        t_a2 = _time_fn(arm_a_fn, inner_iters, sync_fn)

        after = probe()
        observed_states.append(after.thermal_state)
        mem_after = memory_probe()

        post_throttled = is_throttled(after, max_allowed_thermal_state)
        swap_delta_mb = mem_after.swap_used_mb - mem_before.swap_used_mb
        swap_exceeded = swap_grew(mem_before, mem_after, threshold_mb=swap_threshold)
        mem_critical = discard_on_critical_memory_pressure and (
            is_critical_memory_pressure(mem_before) or is_critical_memory_pressure(mem_after)
        )
        mem_discard = swap_exceeded or mem_critical

        if post_throttled:
            discarded_throttled_runs.append(
                {
                    "trial_index": trial_idx,
                    "arm": "abba_trial",
                    "thermal_state": after.thermal_state,
                    "thermal_state_before": before.thermal_state,
                    "thermal_state_after": after.thermal_state,
                    "timestamp_utc": after.timestamp_utc,
                    "reason": "post_trial_throttled",
                }
            )
            retries_used += 1

        if mem_discard:
            if swap_exceeded and mem_critical:
                reason = "swap_growth_and_critical_memory_pressure"
            elif swap_exceeded:
                reason = "swap_growth_exceeded_threshold"
            else:
                reason = "critical_memory_pressure"
            discarded_swap_runs.append(
                {
                    "trial_index": trial_idx,
                    "arm": "abba_trial",
                    "swap_used_mb_before": mem_before.swap_used_mb,
                    "swap_used_mb_after": mem_after.swap_used_mb,
                    "swap_delta_mb": swap_delta_mb,
                    "swap_growth_threshold_mb": swap_threshold,
                    "memory_pressure_free_pct_before": mem_before.memory_pressure_free_pct,
                    "memory_pressure_free_pct_after": mem_after.memory_pressure_free_pct,
                    "memory_pressure_level_before": mem_before.memory_pressure_level,
                    "memory_pressure_level_after": mem_after.memory_pressure_level,
                    "timestamp_utc": mem_after.timestamp_utc,
                    "reason": reason,
                }
            )
            swap_retries_used += 1

        if post_throttled or mem_discard:
            if cooldown_seconds > 0.0:
                sleeper(float(cooldown_seconds))
            stop_thermal = post_throttled and (
                stop_after_first_discard or retries_used > max_throttled_retries
            )
            stop_swap = mem_discard and (
                stop_after_first_swap_discard or swap_retries_used > max_swap_retries
            )
            if stop_thermal or stop_swap:
                break
            continue

        a_ms = 0.5 * (t_a1 + t_a2)
        b_ms = 0.5 * (t_b1 + t_b2)
        arm_a_ms.append(a_ms)
        arm_b_ms.append(b_ms)
        abba_trials.append(
            {
                "trial_index": trial_idx,
                "a1_ms": t_a1,
                "b1_ms": t_b1,
                "b2_ms": t_b2,
                "a2_ms": t_a2,
                "arm_a_ms": a_ms,
                "arm_b_ms": b_ms,
                "diff_ms": b_ms - a_ms,
                "swap_used_mb_before": mem_before.swap_used_mb,
                "swap_used_mb_after": mem_after.swap_used_mb,
                "swap_delta_mb": swap_delta_mb,
                "memory_pressure_free_pct_before": mem_before.memory_pressure_free_pct,
                "memory_pressure_free_pct_after": mem_after.memory_pressure_free_pct,
                "memory_pressure_level_before": mem_before.memory_pressure_level,
                "memory_pressure_level_after": mem_after.memory_pressure_level,
            }
        )

    post_run_memory = memory_probe()

    a_record["raw_trial_ms"] = arm_a_ms
    b_record["raw_trial_ms"] = arm_b_ms

    stats = compute_paired_stats(arm_a_ms, arm_b_ms)

    pre_run_state = observed_states[0]
    post_run_state = observed_states[-1]
    max_observed = max_thermal_state(observed_states)

    default_pass = bool(correctness_passed) and (len(arm_a_ms) >= trials)

    result: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "git_commit": get_git_commit(),
        "versions": collect_versions(),
        "machine": load_machine_info(),
        "thermal_report": {
            "method": "ProcessInfo.thermalState",
            "powermetrics_available": False,
            "gpu_freq_gating": "unavailable_no_sudo",
            "disclosure": THERMAL_DISCLOSURE,
            "pre_run_state": pre_run_state,
            "post_run_state": post_run_state,
            "max_observed_state": max_observed,
            "discarded_throttled_runs": discarded_throttled_runs,
        },
        "memory_report": {
            "method": MEMORY_METHOD,
            "swap_growth_threshold_mb": swap_threshold,
            "discard_on_critical_memory_pressure": bool(discard_on_critical_memory_pressure),
            "memory_pressure_free_pct_before": pre_run_memory.memory_pressure_free_pct,
            "memory_pressure_free_pct_after": post_run_memory.memory_pressure_free_pct,
            "memory_pressure_level_before": pre_run_memory.memory_pressure_level,
            "memory_pressure_level_after": post_run_memory.memory_pressure_level,
            "swap_total_mb_before": pre_run_memory.swap_total_mb,
            "swap_used_mb_before": pre_run_memory.swap_used_mb,
            "swap_free_mb_before": pre_run_memory.swap_free_mb,
            "swap_total_mb_after": post_run_memory.swap_total_mb,
            "swap_used_mb_after": post_run_memory.swap_used_mb,
            "swap_free_mb_after": post_run_memory.swap_free_mb,
            "swap_delta_mb": post_run_memory.swap_used_mb - pre_run_memory.swap_used_mb,
            "discarded_swap_runs": discarded_swap_runs,
            "heavy_processes": heavy_processes,
        },
        "config": {
            "warmup_iters": warmup_iters,
            "trials": trials,
            "inner_iters": inner_iters,
            "interleaving": "ABBA",
            "max_allowed_thermal_state": max_allowed_thermal_state,
            "cooldown_seconds": float(cooldown_seconds),
            "max_throttled_retries": max_throttled_retries,
            "max_swap_retries": max_swap_retries,
            "swap_growth_threshold_mb": swap_threshold,
            "discard_on_critical_memory_pressure": bool(discard_on_critical_memory_pressure),
        },
        "arms": {
            "arm_a": a_record,
            "arm_b": b_record,
        },
        "abba_trials": abba_trials,
        "stats": stats,
        "pass": default_pass,
        "pass_criteria": {
            "correctness_passed": bool(correctness_passed),
            "min_valid_trials": trials,
            "valid_trials": len(arm_a_ms),
            "discarded_trials": len(discarded_throttled_runs),
            "discarded_swap_trials": len(discarded_swap_runs),
            "max_allowed_thermal_state": max_allowed_thermal_state,
            "notes": pass_notes,
        },
    }

    if evaluator_fn is not None:
        eval_pass, extra_criteria = evaluator_fn(result)
        if not isinstance(eval_pass, bool):
            raise ValueError(f"evaluator_fn must return (bool, dict), got pass={eval_pass!r}")
        if not isinstance(extra_criteria, dict):
            raise ValueError(
                f"evaluator_fn extra criteria must be a dict, got {type(extra_criteria).__name__}"
            )
        result["pass"] = eval_pass
        result["pass_criteria"].update(extra_criteria)

    validate_benchmark_result(result, contract=contract)
    return result
