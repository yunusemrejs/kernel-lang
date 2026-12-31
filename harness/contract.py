"""Contract v0.2 loading and strict benchmark_result schema validation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from harness.memory import (
    MEMORY_METHOD,
    MEMORY_PRESSURE_LEVELS,
    classify_memory_pressure,
)
from harness.thermal import THERMAL_ORDER

CONTRACT_VERSION = "0.2"
DEFAULT_CONTRACT_PATH = Path(__file__).resolve().parent.parent / "lang" / "contract" / "v0.2.json"

_ALLOWED_MAX_THERMAL = frozenset({"nominal", "fair"})
_DISCARDED_THERMAL_STATES = frozenset({"fair", "serious", "critical"})
_ALLOWED_DISCARD_ARMS = frozenset({"arm_a", "arm_b", "abba_trial"})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _require_keys(obj: dict[str, Any], keys: tuple[str, ...], ctx: str) -> None:
    missing = [k for k in keys if k not in obj]
    if missing:
        raise ValueError(f"{ctx} missing required keys: {missing}")


def _require_nonempty_str(obj: dict[str, Any], key: str, ctx: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{ctx}.{key} must be a non-empty string, got {val!r}")
    return val


def load_and_validate_contract(path: Path | str | None = None) -> dict[str, Any]:
    """Read lang/contract/v0.2.json and verify pinned CONTRACT_VERSION."""
    contract_path = Path(path) if path is not None else DEFAULT_CONTRACT_PATH
    if not contract_path.exists():
        raise FileNotFoundError(f"Contract file not found: {contract_path}")

    try:
        data = json.loads(contract_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Contract JSON is invalid ({contract_path}): {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Contract root must be a JSON object, got {type(data).__name__}")

    version = data.get("version")
    if version != CONTRACT_VERSION:
        raise ValueError(
            f"Contract version mismatch: expected {CONTRACT_VERSION!r}, got {version!r}"
        )
    if "contract_version" in data and data["contract_version"] != CONTRACT_VERSION:
        raise ValueError(
            f"Contract contract_version mismatch: expected {CONTRACT_VERSION!r}, "
            f"got {data['contract_version']!r}"
        )

    cli_schema = data.get("cli_schema")
    if not isinstance(cli_schema, dict) or not isinstance(cli_schema.get("benchmark_result"), dict):
        raise ValueError("Contract missing cli_schema.benchmark_result definition")

    return data


def _validate_arm_record(arm: Any, ctx: str) -> list[float]:
    if not isinstance(arm, dict):
        raise ValueError(f"{ctx} must be a dict")
    _require_keys(arm, ("name", "backend", "raw_trial_ms"), ctx)
    _require_nonempty_str(arm, "name", ctx)
    _require_nonempty_str(arm, "backend", ctx)

    if "kernel_id" in arm and arm["kernel_id"] is not None:
        if not isinstance(arm["kernel_id"], str):
            raise ValueError(f"{ctx}.kernel_id must be a string")
    if "dtype" in arm and arm["dtype"] is not None:
        if not isinstance(arm["dtype"], str):
            raise ValueError(f"{ctx}.dtype must be a string")
    if "shape" in arm and arm["shape"] is not None:
        if not isinstance(arm["shape"], list) or not all(_is_int(d) for d in arm["shape"]):
            raise ValueError(f"{ctx}.shape must be a list of integers")

    raw = arm["raw_trial_ms"]
    if not isinstance(raw, list):
        raise ValueError(f"{ctx}.raw_trial_ms must be a list")
    for idx, sample in enumerate(raw):
        if not _is_finite_number(sample) or float(sample) < 0.0:
            raise ValueError(
                f"{ctx}.raw_trial_ms[{idx}] must be a finite number >= 0, got {sample!r}"
            )
    return raw


def _validate_stat_summary(stat: Any, ctx: str) -> None:
    if not isinstance(stat, dict):
        raise ValueError(f"{ctx} must be a dict")
    _require_keys(
        stat,
        ("median", "mean", "stddev", "ci_95_low", "ci_95_high", "pct_diff", "ci_method"),
        ctx,
    )
    for field in ("median", "mean", "stddev", "ci_95_low", "ci_95_high", "pct_diff"):
        if not _is_finite_number(stat[field]):
            raise ValueError(f"{ctx}.{field} must be a finite number, got {stat[field]!r}")
    if float(stat["stddev"]) < 0.0:
        raise ValueError(f"{ctx}.stddev must be >= 0, got {stat['stddev']!r}")
    if float(stat["ci_95_low"]) > float(stat["ci_95_high"]):
        raise ValueError(
            f"{ctx}.ci_95_low ({stat['ci_95_low']}) must be <= ci_95_high ({stat['ci_95_high']})"
        )
    _require_nonempty_str(stat, "ci_method", ctx)


def _validate_opt_pressure_pct(val: Any, ctx: str) -> None:
    if val is None:
        return
    if not _is_finite_number(val) or float(val) < 0.0 or float(val) > 100.0:
        raise ValueError(f"{ctx} must be None or a finite number in [0, 100], got {val!r}")


def validate_memory_report(memory_report: dict[str, Any]) -> None:
    """Strictly validate a benchmark memory_report dictionary."""
    ctx = "memory_report"
    if not isinstance(memory_report, dict):
        raise ValueError(f"benchmark_result.memory_report must be a dict, got {type(memory_report).__name__}")

    _require_keys(
        memory_report,
        (
            "method", "memory_pressure_free_pct_before", "memory_pressure_free_pct_after",
            "memory_pressure_level_before", "memory_pressure_level_after",
            "swap_total_mb_before", "swap_used_mb_before", "swap_free_mb_before",
            "swap_total_mb_after", "swap_used_mb_after", "swap_free_mb_after",
            "swap_delta_mb", "discarded_swap_runs", "heavy_processes",
        ),
        ctx,
    )

    if memory_report["method"] != MEMORY_METHOD:
        raise ValueError(f"{ctx}.method must be {MEMORY_METHOD!r}, got {memory_report['method']!r}")

    report_threshold: float | None = None
    if "swap_growth_threshold_mb" in memory_report:
        thr = memory_report["swap_growth_threshold_mb"]
        if not _is_finite_number(thr) or float(thr) < 0.0:
            raise ValueError(
                f"{ctx}.swap_growth_threshold_mb must be a finite number >= 0, got {thr!r}"
            )
        report_threshold = float(thr)
    if "discard_on_critical_memory_pressure" in memory_report:
        if not isinstance(memory_report["discard_on_critical_memory_pressure"], bool):
            raise ValueError(
                f"{ctx}.discard_on_critical_memory_pressure must be a bool, "
                f"got {memory_report['discard_on_critical_memory_pressure']!r}"
            )

    for suffix in ("before", "after"):
        pct_key, lvl_key = f"memory_pressure_free_pct_{suffix}", f"memory_pressure_level_{suffix}"
        pct_val, lvl_val = memory_report[pct_key], memory_report[lvl_key]
        _validate_opt_pressure_pct(pct_val, f"{ctx}.{pct_key}")
        if not isinstance(lvl_val, str) or lvl_val not in MEMORY_PRESSURE_LEVELS:
            raise ValueError(f"{ctx}.{lvl_key} invalid: {lvl_val!r}")
        expected_lvl = classify_memory_pressure(pct_val)
        if lvl_val != expected_lvl:
            raise ValueError(f"{ctx}.{lvl_key}={lvl_val!r} inconsistent with {pct_key}={pct_val!r}")

    for key in (
        "swap_total_mb_before", "swap_used_mb_before", "swap_free_mb_before",
        "swap_total_mb_after", "swap_used_mb_after", "swap_free_mb_after",
    ):
        if not _is_finite_number(memory_report[key]) or float(memory_report[key]) < 0.0:
            raise ValueError(f"{ctx}.{key} must be a finite number >= 0, got {memory_report[key]!r}")

    if not _is_finite_number(memory_report["swap_delta_mb"]):
        raise ValueError(f"{ctx}.swap_delta_mb must be a finite number, got {memory_report['swap_delta_mb']!r}")
    expected_delta = float(memory_report["swap_used_mb_after"]) - float(memory_report["swap_used_mb_before"])
    if not math.isclose(float(memory_report["swap_delta_mb"]), expected_delta, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"{ctx}.swap_delta_mb ({memory_report['swap_delta_mb']}) != {expected_delta}")

    discarded = memory_report["discarded_swap_runs"]
    if not isinstance(discarded, list):
        raise ValueError(f"{ctx}.discarded_swap_runs must be a list")
    for idx, item in enumerate(discarded):
        item_ctx = f"{ctx}.discarded_swap_runs[{idx}]"
        if not isinstance(item, dict):
            raise ValueError(f"{item_ctx} must be a dict")
        _require_keys(
            item,
            (
                "trial_index", "arm", "swap_used_mb_before", "swap_used_mb_after",
                "swap_delta_mb", "memory_pressure_free_pct_before",
                "memory_pressure_free_pct_after", "timestamp_utc", "reason",
            ),
            item_ctx,
        )
        if not _is_int(item["trial_index"]) or item["trial_index"] < 0:
            raise ValueError(f"{item_ctx}.trial_index must be an int >= 0, got {item['trial_index']!r}")
        if item["arm"] not in _ALLOWED_DISCARD_ARMS:
            raise ValueError(f"{item_ctx}.arm invalid: {item['arm']!r}")
        for key in ("swap_used_mb_before", "swap_used_mb_after"):
            if not _is_finite_number(item[key]) or float(item[key]) < 0.0:
                raise ValueError(f"{item_ctx}.{key} must be a finite number >= 0, got {item[key]!r}")
        swap_before, swap_after = float(item["swap_used_mb_before"]), float(item["swap_used_mb_after"])
        expected_item_delta = swap_after - swap_before
        if not _is_finite_number(item["swap_delta_mb"]):
            raise ValueError(
                f"{item_ctx}.swap_delta_mb must be a finite number, got {item['swap_delta_mb']!r}"
            )
        if abs(float(item["swap_delta_mb"]) - expected_item_delta) > 1e-6:
            raise ValueError(
                f"{item_ctx}.swap_delta_mb ({item['swap_delta_mb']}) != {expected_item_delta}"
            )

        if "swap_growth_threshold_mb" in item:
            item_thr_raw = item["swap_growth_threshold_mb"]
            if not _is_finite_number(item_thr_raw) or float(item_thr_raw) < 0.0:
                raise ValueError(
                    f"{item_ctx}.swap_growth_threshold_mb must be a finite number >= 0, "
                    f"got {item_thr_raw!r}"
                )
            item_threshold = float(item_thr_raw)
        else:
            item_threshold = report_threshold if report_threshold is not None else 0.0

        _validate_opt_pressure_pct(item["memory_pressure_free_pct_before"], f"{item_ctx}.memory_pressure_free_pct_before")
        _validate_opt_pressure_pct(item["memory_pressure_free_pct_after"], f"{item_ctx}.memory_pressure_free_pct_after")

        for suffix in ("before", "after"):
            lvl_key = f"memory_pressure_level_{suffix}"
            pct_key = f"memory_pressure_free_pct_{suffix}"
            if lvl_key in item:
                lvl_val = item[lvl_key]
                if not isinstance(lvl_val, str) or lvl_val not in MEMORY_PRESSURE_LEVELS:
                    raise ValueError(f"{item_ctx}.{lvl_key} invalid: {lvl_val!r}")
                expected_lvl = classify_memory_pressure(item[pct_key])
                if lvl_val != expected_lvl:
                    raise ValueError(
                        f"{item_ctx}.{lvl_key}={lvl_val!r} inconsistent with {pct_key}={item[pct_key]!r}"
                    )

        swap_exceeded = expected_item_delta > item_threshold
        mem_critical = (
            item.get("memory_pressure_level_before") == "critical"
            or item.get("memory_pressure_level_after") == "critical"
        )
        if not (swap_exceeded or mem_critical):
            raise ValueError(
                f"{item_ctx} must exceed swap threshold ({item_threshold} MB) or have critical "
                f"memory pressure (got delta={expected_item_delta}, "
                f"levels={item.get('memory_pressure_level_before')!r}/{item.get('memory_pressure_level_after')!r})"
            )

        _require_nonempty_str(item, "timestamp_utc", item_ctx)
        _require_nonempty_str(item, "reason", item_ctx)

    heavy = memory_report["heavy_processes"]
    if not isinstance(heavy, list):
        raise ValueError(f"{ctx}.heavy_processes must be a list")
    for idx, proc in enumerate(heavy):
        proc_ctx = f"{ctx}.heavy_processes[{idx}]"
        if not isinstance(proc, dict):
            raise ValueError(f"{proc_ctx} must be a dict")
        _require_keys(proc, ("pid", "rss_mb", "comm"), proc_ctx)
        if not _is_int(proc["pid"]) or proc["pid"] < 0:
            raise ValueError(f"{proc_ctx}.pid must be an int >= 0, got {proc['pid']!r}")
        if not _is_finite_number(proc["rss_mb"]) or float(proc["rss_mb"]) < 0.0:
            raise ValueError(f"{proc_ctx}.rss_mb must be a finite number >= 0, got {proc['rss_mb']!r}")
        _require_nonempty_str(proc, "comm", proc_ctx)


def validate_benchmark_result(
    result: dict[str, Any],
    contract: dict[str, Any] | None = None,
) -> None:
    """Strictly validate a benchmark result dict against lang/contract/v0.2.json."""
    if contract is None:
        contract = load_and_validate_contract()
    else:
        if not isinstance(contract, dict) or contract.get("version") != CONTRACT_VERSION:
            raise ValueError(
                f"Provided contract must have version == {CONTRACT_VERSION!r}"
            )

    if not isinstance(result, dict):
        raise ValueError(f"benchmark_result must be a dict, got {type(result).__name__}")

    schema_required = tuple(contract["cli_schema"]["benchmark_result"]["required"])
    _require_keys(result, schema_required, "benchmark_result")

    if result["contract_version"] != CONTRACT_VERSION:
        raise ValueError(
            f"benchmark_result.contract_version must be {CONTRACT_VERSION!r}, "
            f"got {result['contract_version']!r}"
        )

    git_commit = result["git_commit"]
    if not isinstance(git_commit, str) or len(git_commit.strip()) < 7:
        raise ValueError(f"benchmark_result.git_commit must be a string with len >= 7, got {git_commit!r}")

    # versions
    versions = result["versions"]
    if not isinstance(versions, dict):
        raise ValueError("benchmark_result.versions must be a dict")
    _require_keys(versions, ("python", "mlx", "numpy", "swift", "os", "os_build"), "versions")
    for key in ("python", "mlx", "numpy", "swift", "os", "os_build"):
        _require_nonempty_str(versions, key, "versions")

    # machine
    machine = result["machine"]
    if not isinstance(machine, dict):
        raise ValueError("benchmark_result.machine must be a dict")
    _require_keys(
        machine,
        ("model_name", "model_identifier", "chip", "gpu_cores", "memory_gb"),
        "machine",
    )
    for key in ("model_name", "model_identifier", "chip"):
        _require_nonempty_str(machine, key, "machine")
    for key in ("gpu_cores", "memory_gb"):
        if not _is_int(machine[key]) or machine[key] < 1:
            raise ValueError(f"machine.{key} must be an integer >= 1, got {machine[key]!r}")
    if "apple_gpu_family" in machine and machine["apple_gpu_family"] is not None:
        if not _is_int(machine["apple_gpu_family"]) or machine["apple_gpu_family"] < 1:
            raise ValueError(
                f"machine.apple_gpu_family must be an integer >= 1, got {machine['apple_gpu_family']!r}"
            )

    # thermal_report
    thermal = result["thermal_report"]
    if not isinstance(thermal, dict):
        raise ValueError("benchmark_result.thermal_report must be a dict")
    _require_keys(
        thermal,
        (
            "method",
            "powermetrics_available",
            "gpu_freq_gating",
            "disclosure",
            "max_observed_state",
            "discarded_throttled_runs",
        ),
        "thermal_report",
    )
    if thermal["method"] != "ProcessInfo.thermalState":
        raise ValueError(
            f"thermal_report.method must be 'ProcessInfo.thermalState', got {thermal['method']!r}"
        )
    if thermal["powermetrics_available"] is not False:
        raise ValueError(
            f"thermal_report.powermetrics_available must be False, got {thermal['powermetrics_available']!r}"
        )
    if thermal["gpu_freq_gating"] != "unavailable_no_sudo":
        raise ValueError(
            f"thermal_report.gpu_freq_gating must be 'unavailable_no_sudo', "
            f"got {thermal['gpu_freq_gating']!r}"
        )
    disclosure = _require_nonempty_str(thermal, "disclosure", "thermal_report")
    if "ProcessInfo.thermalState" not in disclosure or "powermetrics" not in disclosure:
        raise ValueError(
            "thermal_report.disclosure must mention both 'ProcessInfo.thermalState' and 'powermetrics'"
        )
    if thermal["max_observed_state"] not in THERMAL_ORDER:
        raise ValueError(
            f"thermal_report.max_observed_state invalid: {thermal['max_observed_state']!r}"
        )
    for opt_state in ("pre_run_state", "post_run_state"):
        if opt_state in thermal and thermal[opt_state] is not None:
            if thermal[opt_state] not in THERMAL_ORDER:
                raise ValueError(f"thermal_report.{opt_state} invalid: {thermal[opt_state]!r}")

    discarded = thermal["discarded_throttled_runs"]
    if not isinstance(discarded, list):
        raise ValueError("thermal_report.discarded_throttled_runs must be a list")
    for idx, item in enumerate(discarded):
        ctx = f"thermal_report.discarded_throttled_runs[{idx}]"
        if not isinstance(item, dict):
            raise ValueError(f"{ctx} must be a dict")
        _require_keys(
            item,
            (
                "trial_index",
                "arm",
                "thermal_state",
                "thermal_state_before",
                "thermal_state_after",
                "timestamp_utc",
            ),
            ctx,
        )
        if not _is_int(item["trial_index"]) or item["trial_index"] < 0:
            raise ValueError(f"{ctx}.trial_index must be an int >= 0, got {item['trial_index']!r}")
        if item["arm"] not in _ALLOWED_DISCARD_ARMS:
            raise ValueError(
                f"{ctx}.arm must be one of {sorted(_ALLOWED_DISCARD_ARMS)}, got {item['arm']!r}"
            )
        if item["thermal_state"] not in _DISCARDED_THERMAL_STATES:
            raise ValueError(
                f"{ctx}.thermal_state must be one of {sorted(_DISCARDED_THERMAL_STATES)}, "
                f"got {item['thermal_state']!r}"
            )
        if item["thermal_state_before"] not in THERMAL_ORDER:
            raise ValueError(
                f"{ctx}.thermal_state_before invalid: {item['thermal_state_before']!r}"
            )
        if item["thermal_state_after"] not in THERMAL_ORDER:
            raise ValueError(
                f"{ctx}.thermal_state_after invalid: {item['thermal_state_after']!r}"
            )
        _require_nonempty_str(item, "timestamp_utc", ctx)

    # config
    config = result["config"]
    if not isinstance(config, dict):
        raise ValueError("benchmark_result.config must be a dict")
    _require_keys(
        config,
        ("warmup_iters", "trials", "inner_iters", "interleaving", "max_allowed_thermal_state"),
        "config",
    )
    for key in ("warmup_iters", "trials", "inner_iters"):
        if not _is_int(config[key]) or config[key] < 1:
            raise ValueError(f"config.{key} must be an integer >= 1, got {config[key]!r}")
    if config["interleaving"] != "ABBA":
        raise ValueError(f"config.interleaving must be 'ABBA', got {config['interleaving']!r}")
    if config["max_allowed_thermal_state"] not in _ALLOWED_MAX_THERMAL:
        raise ValueError(
            f"config.max_allowed_thermal_state must be in {sorted(_ALLOWED_MAX_THERMAL)}, "
            f"got {config['max_allowed_thermal_state']!r}"
        )
    if "swap_growth_threshold_mb" in config:
        if not _is_finite_number(config["swap_growth_threshold_mb"]) or float(config["swap_growth_threshold_mb"]) < 0.0:
            raise ValueError(
                f"config.swap_growth_threshold_mb must be a finite number >= 0, "
                f"got {config['swap_growth_threshold_mb']!r}"
            )
    if "discard_on_critical_memory_pressure" in config:
        if not isinstance(config["discard_on_critical_memory_pressure"], bool):
            raise ValueError(
                "config.discard_on_critical_memory_pressure must be a bool, "
                f"got {config['discard_on_critical_memory_pressure']!r}"
            )

    # arms
    arms = result["arms"]
    if not isinstance(arms, dict):
        raise ValueError("benchmark_result.arms must be a dict")
    _require_keys(arms, ("arm_a", "arm_b"), "arms")
    raw_a = _validate_arm_record(arms["arm_a"], "arms.arm_a")
    raw_b = _validate_arm_record(arms["arm_b"], "arms.arm_b")
    if len(raw_a) != len(raw_b):
        raise ValueError(
            f"arms.arm_a.raw_trial_ms ({len(raw_a)}) and arms.arm_b.raw_trial_ms ({len(raw_b)}) "
            "must have equal length"
        )

    # stats
    stats = result["stats"]
    if not isinstance(stats, dict):
        raise ValueError("benchmark_result.stats must be a dict")
    _require_keys(stats, ("arm_a", "arm_b", "paired_diff"), "stats")
    _validate_stat_summary(stats["arm_a"], "stats.arm_a")
    _validate_stat_summary(stats["arm_b"], "stats.arm_b")
    _validate_stat_summary(stats["paired_diff"], "stats.paired_diff")

    # pass & pass_criteria
    if not isinstance(result["pass"], bool):
        raise ValueError(f"benchmark_result.pass must be a bool, got {result['pass']!r}")

    criteria = result["pass_criteria"]
    if not isinstance(criteria, dict):
        raise ValueError("benchmark_result.pass_criteria must be a dict")
    _require_keys(
        criteria,
        ("correctness_passed", "min_valid_trials", "max_allowed_thermal_state"),
        "pass_criteria",
    )
    if not isinstance(criteria["correctness_passed"], bool):
        raise ValueError(
            f"pass_criteria.correctness_passed must be a bool, got {criteria['correctness_passed']!r}"
        )
    if not _is_int(criteria["min_valid_trials"]) or criteria["min_valid_trials"] < 0:
        raise ValueError(
            f"pass_criteria.min_valid_trials must be an integer >= 0, "
            f"got {criteria['min_valid_trials']!r}"
        )
    if criteria["max_allowed_thermal_state"] not in _ALLOWED_MAX_THERMAL:
        raise ValueError(
            f"pass_criteria.max_allowed_thermal_state must be in {sorted(_ALLOWED_MAX_THERMAL)}, "
            f"got {criteria['max_allowed_thermal_state']!r}"
        )
    if "target_pct_diff_threshold" in criteria and criteria["target_pct_diff_threshold"] is not None:
        if not _is_finite_number(criteria["target_pct_diff_threshold"]):
            raise ValueError("pass_criteria.target_pct_diff_threshold must be a finite number")
    if "notes" in criteria and criteria["notes"] is not None:
        if not isinstance(criteria["notes"], str):
            raise ValueError("pass_criteria.notes must be a string")
    if "discarded_swap_trials" in criteria and criteria["discarded_swap_trials"] is not None:
        if not _is_int(criteria["discarded_swap_trials"]) or criteria["discarded_swap_trials"] < 0:
            raise ValueError(
                f"pass_criteria.discarded_swap_trials must be an integer >= 0, "
                f"got {criteria['discarded_swap_trials']!r}"
            )

    # Optional abba_trials per-trial raw swap & memory pressure validation
    if "abba_trials" in result:
        abba_trials = result["abba_trials"]
        if not isinstance(abba_trials, list):
            raise ValueError("benchmark_result.abba_trials must be a list")
        _swap_keys = ("swap_used_mb_before", "swap_used_mb_after", "swap_delta_mb")
        for idx, trial in enumerate(abba_trials):
            t_ctx = f"abba_trials[{idx}]"
            if not isinstance(trial, dict):
                raise ValueError(f"{t_ctx} must be a dict")
            if any(k in trial for k in _swap_keys):
                _require_keys(trial, _swap_keys, t_ctx)
                for key in ("swap_used_mb_before", "swap_used_mb_after"):
                    if not _is_finite_number(trial[key]) or float(trial[key]) < 0.0:
                        raise ValueError(
                            f"{t_ctx}.{key} must be a finite number >= 0, got {trial[key]!r}"
                        )
                if not _is_finite_number(trial["swap_delta_mb"]):
                    raise ValueError(
                        f"{t_ctx}.swap_delta_mb must be a finite number, got {trial['swap_delta_mb']!r}"
                    )
                expected_tdelta = float(trial["swap_used_mb_after"]) - float(trial["swap_used_mb_before"])
                if abs(float(trial["swap_delta_mb"]) - expected_tdelta) > 1e-6:
                    raise ValueError(
                        f"{t_ctx}.swap_delta_mb ({trial['swap_delta_mb']}) != {expected_tdelta}"
                    )
            for suffix in ("before", "after"):
                pct_key = f"memory_pressure_free_pct_{suffix}"
                lvl_key = f"memory_pressure_level_{suffix}"
                if pct_key in trial:
                    _validate_opt_pressure_pct(trial[pct_key], f"{t_ctx}.{pct_key}")
                if lvl_key in trial:
                    lvl_val = trial[lvl_key]
                    if not isinstance(lvl_val, str) or lvl_val not in MEMORY_PRESSURE_LEVELS:
                        raise ValueError(f"{t_ctx}.{lvl_key} invalid: {lvl_val!r}")
                    if pct_key in trial:
                        expected_lvl = classify_memory_pressure(trial[pct_key])
                        if lvl_val != expected_lvl:
                            raise ValueError(
                                f"{t_ctx}.{lvl_key}={lvl_val!r} inconsistent with {pct_key}={trial[pct_key]!r}"
                            )

    # Optional memory_report (validated strictly whenever present)
    if "memory_report" in result:
        validate_memory_report(result["memory_report"])
