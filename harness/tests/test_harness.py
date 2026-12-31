"""Comprehensive unit and boundary tests for kernel-lang benchmark harness."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import stat
import subprocess
import pytest

import harness
import harness.memory as memory_mod

from harness.bench import (
    CONTRACT_VERSION,
    collect_versions,
    get_git_commit,
    load_machine_info,
    run_abba_benchmark,
)
from harness.contract import (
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
    DEFAULT_THERMAL_PROBE_BIN,
    THERMAL_DISCLOSURE,
    THERMAL_ORDER,
    ThermalReading,
    is_throttled,
    max_thermal_state,
    probe_thermal,
)


def _reading(state: str, ts: str = "2026-01-01T00:00:00Z") -> ThermalReading:
    return ThermalReading(
        thermal_state=state,
        raw_value=THERMAL_ORDER[state],
        gpu_freq_gating="unavailable_no_sudo",
        timestamp_utc=ts,
    )


def _mem(
    free_pct: float | None = 55.0,
    swap_used_mb: float = 1024.0,
    swap_total_mb: float = 8192.0,
    ts: str = "2026-01-01T00:00:00Z",
    source: str = "mock",
) -> MemorySnapshot:
    return MemorySnapshot(
        memory_pressure_free_pct=free_pct,
        memory_pressure_level=classify_memory_pressure(free_pct),
        swap_total_mb=swap_total_mb,
        swap_used_mb=swap_used_mb,
        swap_free_mb=max(0.0, swap_total_mb - swap_used_mb),
        timestamp_utc=ts,
        pressure_source=source,
    )


def _heavy_procs() -> list[dict]:
    return [
        {"pid": 1001, "rss_mb": 512.5, "comm": "python3"},
        {"pid": 2002, "rss_mb": 256.25, "comm": "Metal Compiler (Helper)"},
    ]


def _arm_meta(name: str, backend: str = "mlx_metal_kernel") -> dict:
    return {
        "name": name,
        "backend": backend,
        "kernel_id": f"kl_{name}",
        "shape": [1024],
        "dtype": "f32",
    }


# ---------------------------------------------------------------------------
# 1. Live Swift thermal_probe & thermal.py helpers
# ---------------------------------------------------------------------------


def test_live_swift_thermal_probe() -> None:
    assert DEFAULT_THERMAL_PROBE_BIN.exists(), "harness/bin/thermal_probe must be compiled"
    reading = probe_thermal()
    assert reading.thermal_state in THERMAL_ORDER
    assert reading.raw_value == THERMAL_ORDER[reading.thermal_state]
    assert reading.gpu_freq_gating == "unavailable_no_sudo"
    assert reading.timestamp_utc.endswith("Z")


def test_probe_thermal_negative_boundaries(tmp_path: Path) -> None:
    # Missing binary
    with pytest.raises(FileNotFoundError):
        probe_thermal(tmp_path / "does_not_exist")

    # Non-executable file
    non_exec = tmp_path / "not_exec"
    non_exec.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    non_exec.chmod(0o644)
    with pytest.raises(RuntimeError, match="not executable"):
        probe_thermal(non_exec)

    # Corrupt JSON output
    bad_json = tmp_path / "bad_json"
    bad_json.write_text("#!/bin/sh\necho 'not-json'\n", encoding="utf-8")
    bad_json.chmod(0o755)
    with pytest.raises(RuntimeError, match="invalid JSON"):
        probe_thermal(bad_json)

    # Mismatched raw_value
    bad_raw = tmp_path / "bad_raw"
    bad_raw.write_text(
        '#!/bin/sh\necho \'{"thermal_state":"nominal","raw_value":2,"gpu_freq_gating":"unavailable_no_sudo"}\'\n',
        encoding="utf-8",
    )
    bad_raw.chmod(0o755)
    with pytest.raises(RuntimeError, match="Mismatched raw_value"):
        probe_thermal(bad_raw)

    # Non-zero exit code
    fail_bin = tmp_path / "fail_bin"
    fail_bin.write_text("#!/bin/sh\necho boom >&2\nexit 2\n", encoding="utf-8")
    fail_bin.chmod(stat.S_IRWXU)
    with pytest.raises(RuntimeError, match="exited with code 2"):
        probe_thermal(fail_bin)


def test_is_throttled_and_max_thermal_state() -> None:
    assert not is_throttled(_reading("nominal"), "nominal")
    assert is_throttled(_reading("fair"), "nominal")
    assert is_throttled(_reading("serious"), "nominal")
    assert is_throttled(_reading("critical"), "nominal")

    assert not is_throttled(_reading("nominal"), "fair")
    assert not is_throttled(_reading("fair"), "fair")
    assert is_throttled(_reading("serious"), "fair")
    assert is_throttled(_reading("critical"), "fair")

    assert max_thermal_state(["nominal", "fair", "nominal"]) == "fair"
    assert max_thermal_state(["fair", "critical", "serious"]) == "critical"

    with pytest.raises(ValueError):
        is_throttled(_reading("nominal"), "invalid_state")
    with pytest.raises(ValueError):
        max_thermal_state([])
    with pytest.raises(ValueError):
        max_thermal_state(["nominal", "melted"])


# ---------------------------------------------------------------------------
# 2. Exact Student-t 95% critical values, stats, and fmt_trunc
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("df", "expected"),
    [
        (1, 12.706204736174703),
        (2, 4.302652729749464),
        (3, 3.182446305283709),
        (5, 2.570581835636310),
        (9, 2.262157162798205),
        (24, 2.063898561628023),
        (29, 2.045229642132701),
        (100, 1.983971518523549),
        (1000000, 1.959966356897089),
    ],
)
def test_student_t_crit_95_exact(df: int, expected: float) -> None:
    got = student_t_crit_95(df)
    assert math.isclose(got, expected, rel_tol=0.0, abs_tol=1e-10), f"df={df}: {got} vs {expected}"

    # Independent cross-check: Simpson integration of Student-t PDF on [0, t] must equal 0.475
    if df <= 100:
        n_steps = 2000
        h = got / n_steps
        coeff = math.exp(
            math.lgamma(0.5 * (df + 1.0))
            - 0.5 * math.log(df * math.pi)
            - math.lgamma(0.5 * df)
        )

        def pdf(x: float) -> float:
            return coeff * math.exp(-0.5 * (df + 1.0) * math.log1p((x * x) / df))

        acc = pdf(0.0) + pdf(got)
        for i in range(1, n_steps):
            acc += (4.0 if i % 2 == 1 else 2.0) * pdf(i * h)
        half_area = acc * (h / 3.0)
        assert math.isclose(half_area, 0.475, abs_tol=1e-9), f"df={df}: integral={half_area}"


def test_student_t_crit_95_invalid_df() -> None:
    for bad in (0, -1, -100, True, False, 1.5, "9"):
        with pytest.raises(ValueError):
            student_t_crit_95(bad)  # type: ignore[arg-type]


def test_fmt_trunc_never_rounds_up() -> None:
    assert fmt_trunc(1.99999, 4) == "1.9999"
    assert fmt_trunc(0.12349, 4) == "0.1234"
    assert fmt_trunc(0.1234, 4) == "0.1234"
    assert fmt_trunc(0.9999999, 4) == "0.9999"
    assert fmt_trunc(-1.99999, 4) == "-1.9999"
    assert fmt_trunc(-0.00009, 4) == "0.0000"
    assert fmt_trunc(9.99999, 0) == "9"
    assert fmt_trunc(0, 4) == "0.0000"
    assert fmt_trunc(12.3456789, 2) == "12.34"

    for bad_val in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            fmt_trunc(bad_val, 4)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fmt_trunc(1.23, -1)


def test_summarize_series_and_paired_stats() -> None:
    empty = summarize_series([])
    assert empty["n"] == 0
    assert empty["note"] == "insufficient_samples"
    assert empty["median"] == 0.0 and empty["stddev"] == 0.0

    single = summarize_series([4.25])
    assert single["n"] == 1
    assert single["mean"] == 4.25
    assert single["stddev"] == 0.0
    assert single["ci_95_low"] == 4.25
    assert single["ci_95_high"] == 4.25

    arm_a = [10.0, 10.2, 9.8, 10.1, 9.9, 10.0, 10.3, 9.7, 10.0, 10.0]
    arm_b = [9.0, 9.2, 8.8, 9.1, 8.9, 9.0, 9.3, 8.7, 9.0, 9.0]
    paired = compute_paired_stats(arm_a, arm_b)

    assert paired["arm_a"]["pct_diff"] == 0.0
    assert math.isclose(paired["arm_a"]["median"], 10.0, abs_tol=1e-12)
    assert math.isclose(paired["arm_b"]["median"], 9.0, abs_tol=1e-12)
    assert math.isclose(paired["arm_b"]["pct_diff"], -10.0, abs_tol=1e-12)

    # Every pair has d_i = -1.0 -> mean=-1.0, stddev=0.0, ci=[-1.0, -1.0], pct_diff=-10.0%
    diff = paired["paired_diff"]
    assert math.isclose(diff["mean"], -1.0, abs_tol=1e-12)
    assert math.isclose(diff["stddev"], 0.0, abs_tol=1e-12)
    assert math.isclose(diff["pct_diff"], -10.0, abs_tol=1e-12)
    assert math.isclose(diff["pct_diff_median"], -10.0, abs_tol=1e-12)
    assert math.isclose(diff["ci_95_pct_low"], -10.0, abs_tol=1e-12)
    assert math.isclose(diff["ci_95_pct_high"], -10.0, abs_tol=1e-12)
    assert math.isclose(diff["ci_95_half_width_pct"], 0.0, abs_tol=1e-12)

    # Non-zero variance paired differences checked against hand formula
    a2 = [10.0, 10.0, 10.0, 10.0]
    b2 = [11.0, 13.0, 11.0, 13.0]  # diffs = [1, 3, 1, 3], mean=2, s=sqrt(4/3), se=sqrt(1/3)
    p2 = compute_paired_stats(a2, b2)
    d2 = p2["paired_diff"]
    expected_s = math.sqrt(4.0 / 3.0)
    expected_hw = student_t_crit_95(3) * expected_s / 2.0
    assert math.isclose(d2["mean"], 2.0, abs_tol=1e-12)
    assert math.isclose(d2["stddev"], expected_s, abs_tol=1e-12)
    assert math.isclose(d2["ci_95_half_width"], expected_hw, abs_tol=1e-12)
    assert math.isclose(d2["ci_95_low"], 2.0 - expected_hw, abs_tol=1e-12)
    assert math.isclose(d2["ci_95_high"], 2.0 + expected_hw, abs_tol=1e-12)
    assert math.isclose(d2["pct_diff"], 20.0, abs_tol=1e-12)
    assert math.isclose(d2["ci_95_pct_low"], (2.0 - expected_hw) * 10.0, abs_tol=1e-12)
    assert math.isclose(d2["ci_95_pct_high"], (2.0 + expected_hw) * 10.0, abs_tol=1e-12)

    # Mismatched lengths and NaN rejected
    with pytest.raises(ValueError):
        compute_paired_stats([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        summarize_series([1.0, float("nan")])


# ---------------------------------------------------------------------------
# 3. ABBA ordering, thermal discarding, recovery, and contract compliance
# ---------------------------------------------------------------------------


def test_abba_exact_ordering_and_sync() -> None:
    events: list[str] = []

    def arm_a() -> None:
        events.append("A")

    def arm_b() -> None:
        events.append("B")

    def sync() -> None:
        events.append("S")

    result = run_abba_benchmark(
        arm_a,
        arm_b,
        arm_a_meta=_arm_meta("baseline"),
        arm_b_meta=_arm_meta("candidate"),
        sync_fn=sync,
        warmup_iters=2,
        trials=2,
        inner_iters=3,
        probe_fn=lambda: _reading("nominal"),
        memory_probe_fn=lambda: _mem(),
        heavy_processes_fn=_heavy_procs,
    )

    expected_warmup = ["A", "S", "B", "S"] * 2
    expected_trial = (
        ["A", "A", "A", "S"]
        + ["B", "B", "B", "S"]
        + ["B", "B", "B", "S"]
        + ["A", "A", "A", "S"]
    )
    assert events == expected_warmup + expected_trial * 2
    assert result["pass"] is True
    assert len(result["arms"]["arm_a"]["raw_trial_ms"]) == 2
    assert len(result["arms"]["arm_b"]["raw_trial_ms"]) == 2
    assert len(result["abba_trials"]) == 2
    assert result["config"]["interleaving"] == "ABBA"
    validate_benchmark_result(result)


def test_throttled_pre_and_post_trial_discard_and_recovery() -> None:
    # Trial 0 attempt 1: pre-trial serious -> discard
    # Trial 0 attempt 2: before nominal, after fair -> discard
    # Trial 0 attempt 3: before nominal, after nominal -> accept
    # Trial 1 attempt 1: before nominal, after nominal -> accept
    sequence = iter(
        [
            _reading("serious", "2026-01-01T00:00:01Z"),
            _reading("nominal", "2026-01-01T00:00:02Z"),
            _reading("fair", "2026-01-01T00:00:03Z"),
            _reading("nominal", "2026-01-01T00:00:04Z"),
            _reading("nominal", "2026-01-01T00:00:05Z"),
            _reading("nominal", "2026-01-01T00:00:06Z"),
            _reading("nominal", "2026-01-01T00:00:07Z"),
        ]
    )
    sleeps: list[float] = []

    result = run_abba_benchmark(
        lambda: None,
        lambda: None,
        arm_a_meta=_arm_meta("baseline"),
        arm_b_meta=_arm_meta("candidate"),
        warmup_iters=1,
        trials=2,
        inner_iters=2,
        max_allowed_thermal_state="nominal",
        cooldown_seconds=0.25,
        max_throttled_retries=5,
        probe_fn=lambda: next(sequence),
        memory_probe_fn=lambda: _mem(),
        heavy_processes_fn=_heavy_procs,
        sleep_fn=sleeps.append,
    )

    assert result["pass"] is True
    assert sleeps == [0.25, 0.25]
    assert len(result["arms"]["arm_a"]["raw_trial_ms"]) == 2
    assert result["thermal_report"]["max_observed_state"] == "serious"
    assert result["thermal_report"]["pre_run_state"] == "serious"
    assert result["thermal_report"]["post_run_state"] == "nominal"

    discarded = result["thermal_report"]["discarded_throttled_runs"]
    assert len(discarded) == 2
    assert discarded[0]["trial_index"] == 0
    assert discarded[0]["reason"] == "pre_trial_throttled"
    assert discarded[0]["thermal_state"] == "serious"
    assert discarded[0]["thermal_state_before"] == "serious"
    assert discarded[0]["thermal_state_after"] == "serious"

    assert discarded[1]["trial_index"] == 0
    assert discarded[1]["reason"] == "post_trial_throttled"
    assert discarded[1]["thermal_state"] == "fair"
    assert discarded[1]["thermal_state_before"] == "nominal"
    assert discarded[1]["thermal_state_after"] == "fair"
    validate_benchmark_result(result)


def test_stop_after_first_discard_and_custom_max_thermal() -> None:
    # Stop after first discard -> 0 valid trials, clean insufficient_samples stats, valid schema
    res_stopped = run_abba_benchmark(
        lambda: None,
        lambda: None,
        arm_a_meta=_arm_meta("baseline"),
        arm_b_meta=_arm_meta("candidate"),
        warmup_iters=1,
        trials=3,
        inner_iters=1,
        max_allowed_thermal_state="nominal",
        stop_after_first_discard=True,
        probe_fn=lambda: _reading("critical"),
        memory_probe_fn=lambda: _mem(),
        heavy_processes_fn=_heavy_procs,
    )
    assert res_stopped["pass"] is False
    assert len(res_stopped["arms"]["arm_a"]["raw_trial_ms"]) == 0
    assert len(res_stopped["thermal_report"]["discarded_throttled_runs"]) == 1
    assert res_stopped["stats"]["arm_a"]["note"] == "insufficient_samples"
    validate_benchmark_result(res_stopped)

    # Custom max_allowed_thermal_state="fair" accepts fair, discards serious
    seq = iter([_reading("fair"), _reading("fair"), _reading("serious"), _reading("fair"), _reading("fair")])
    res_fair = run_abba_benchmark(
        lambda: None,
        lambda: None,
        arm_a_meta=_arm_meta("baseline"),
        arm_b_meta=_arm_meta("candidate"),
        warmup_iters=1,
        trials=2,
        inner_iters=1,
        max_allowed_thermal_state="fair",
        probe_fn=lambda: next(seq),
        memory_probe_fn=lambda: _mem(),
        heavy_processes_fn=_heavy_procs,
    )
    assert res_fair["pass"] is True
    assert len(res_fair["arms"]["arm_a"]["raw_trial_ms"]) == 2
    assert len(res_fair["thermal_report"]["discarded_throttled_runs"]) == 1
    assert res_fair["thermal_report"]["discarded_throttled_runs"][0]["thermal_state"] == "serious"
    validate_benchmark_result(res_fair)


def test_evaluator_fn_and_live_probe_end_to_end() -> None:
    def custom_eval(res: dict) -> tuple[bool, dict]:
        return (
            res["pass_criteria"]["correctness_passed"] and len(res["arms"]["arm_a"]["raw_trial_ms"]) >= 1,
            {"target_pct_diff_threshold": 5.0, "notes": "custom evaluator ok"},
        )

    # Uses real compiled Swift thermal_probe binary (unless machine is currently throttled,
    # in which case stop_after_first_discard keeps the test deterministic and fast!)
    res = run_abba_benchmark(
        lambda: sum(range(100)),
        lambda: sum(range(100)),
        arm_a_meta=_arm_meta("py_a"),
        arm_b_meta=_arm_meta("py_b"),
        warmup_iters=1,
        trials=2,
        inner_iters=2,
        max_allowed_thermal_state="fair",
        stop_after_first_discard=True,
        stop_after_first_swap_discard=True,
        evaluator_fn=custom_eval,
    )
    validate_benchmark_result(res)
    assert res["contract_version"] == CONTRACT_VERSION
    assert res["pass_criteria"]["target_pct_diff_threshold"] == 5.0
    assert res["pass_criteria"]["notes"] == "custom evaluator ok"
    assert len(get_git_commit()) >= 7
    versions = collect_versions()
    assert set(versions.keys()) == {"python", "mlx", "numpy", "swift", "os", "os_build"}
    machine = load_machine_info()
    assert machine["chip"]


# ---------------------------------------------------------------------------
# 4. Contract v0.2 validation & negative boundary tests
# ---------------------------------------------------------------------------


def test_contract_validation_and_negative_mutations(tmp_path: Path) -> None:
    contract = load_and_validate_contract()
    assert contract["version"] == CONTRACT_VERSION == "0.2"
    assert contract["codegen_abi"]["frozen_target"] == "mlx_metal_kernel"

    # Wrong version in contract file
    bad_contract_file = tmp_path / "bad_contract.json"
    bad_contract_file.write_text(json.dumps({"version": "9.9"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Contract version mismatch"):
        load_and_validate_contract(bad_contract_file)

    valid_res = run_abba_benchmark(
        lambda: None,
        lambda: None,
        arm_a_meta=_arm_meta("a"),
        arm_b_meta=_arm_meta("b"),
        warmup_iters=1,
        trials=2,
        inner_iters=1,
        probe_fn=lambda: _reading("nominal"),
        memory_probe_fn=lambda: _mem(),
        heavy_processes_fn=_heavy_procs,
    )
    validate_benchmark_result(valid_res, contract)

    # Mutations that MUST all fail validation
    mutations = [
        lambda r: r.__setitem__("contract_version", "0.1"),
        lambda r: r.pop("memory_report"),
        lambda r: r.__setitem__("git_commit", "short"),
        lambda r: r["thermal_report"].__setitem__("method", "powermetrics"),
        lambda r: r["thermal_report"].__setitem__("powermetrics_available", True),
        lambda r: r["thermal_report"].__setitem__("gpu_freq_gating", "enabled"),
        lambda r: r["thermal_report"].__setitem__("disclosure", "missing keywords"),
        lambda r: r["config"].__setitem__("interleaving", "AABB"),
        lambda r: r["config"].__setitem__("max_allowed_thermal_state", "serious"),
        lambda r: r["arms"]["arm_a"]["raw_trial_ms"].append(1.0),  # length mismatch
        lambda r: r["stats"]["arm_a"].__setitem__("stddev", -0.1),
        lambda r: r["stats"]["arm_a"].__setitem__("ci_95_low", r["stats"]["arm_a"]["ci_95_high"] + 1.0),
        lambda r: r.__setitem__("pass", 1),  # int instead of bool
        lambda r: r["thermal_report"]["discarded_throttled_runs"].append(
            {
                "trial_index": 0,
                "arm": "abba_trial",
                "thermal_state": "nominal",  # nominal cannot be a throttled discard!
                "thermal_state_before": "nominal",
                "thermal_state_after": "nominal",
                "timestamp_utc": "2026-01-01T00:00:00Z",
            }
        ),
    ]
    for idx, mutate in enumerate(mutations):
        broken = copy.deepcopy(valid_res)
        mutate(broken)
        with pytest.raises(ValueError, match="."):
            validate_benchmark_result(broken, contract)


# ---------------------------------------------------------------------------
# 5. Markdown & JSON report generation
# ---------------------------------------------------------------------------


def test_render_markdown_and_write_report(tmp_path: Path) -> None:
    seq = iter(
        [
            _reading("serious", "2026-01-01T00:00:01Z"),
            _reading("nominal", "2026-01-01T00:00:02Z"),
            _reading("nominal", "2026-01-01T00:00:03Z"),
        ]
    )
    res = run_abba_benchmark(
        lambda: None,
        lambda: None,
        arm_a_meta=_arm_meta("baseline"),
        arm_b_meta=_arm_meta("candidate"),
        warmup_iters=1,
        trials=1,
        inner_iters=1,
        probe_fn=lambda: next(seq),
        memory_probe_fn=lambda: _mem(),
        heavy_processes_fn=_heavy_procs,
    )
    # Inject a stat value that would round up to 2.0000 if fmt_trunc wasn't used
    res["stats"]["arm_a"]["median"] = 1.99999
    res["stats"]["arm_a"]["mean"] = 1.99999
    res["stats"]["arm_a"]["ci_95_low"] = 1.99999
    res["stats"]["arm_a"]["ci_95_high"] = 1.99999

    md = render_markdown(res)
    assert THERMAL_DISCLOSURE in md
    assert "1.9999" in md
    assert "2.0000" not in md
    assert "2026-01-01T00:00:01Z" in md
    assert "`serious`" in md
    assert res["machine"]["chip"] in md
    assert res["versions"]["python"] in md

    json_out = tmp_path / "reports" / "bench.json"
    md_out = tmp_path / "reports" / "bench.md"
    write_report(res, json_out, md_out)
    assert json_out.exists() and md_out.exists()
    reloaded = json.loads(json_out.read_text(encoding="utf-8"))
    validate_benchmark_result(reloaded)
    assert THERMAL_DISCLOSURE in md_out.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 6. Memory pressure, swap growth gating, and heavy processes
# ---------------------------------------------------------------------------


def test_live_memory_and_heavy_processes_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    snap = probe_memory()
    assert isinstance(snap, MemorySnapshot)
    assert snap.memory_pressure_level in MEMORY_PRESSURE_LEVELS
    assert snap.pressure_source in MEMORY_PRESSURE_SOURCES
    if snap.memory_pressure_free_pct is not None:
        assert 0.0 <= snap.memory_pressure_free_pct <= 100.0
    assert snap.swap_total_mb >= 0.0 and snap.swap_used_mb >= 0.0 and snap.swap_free_mb >= 0.0
    assert snap.timestamp_utc.endswith("Z")

    procs = snapshot_heavy_processes(top_n=5)
    assert 1 <= len(procs) <= 5
    for idx, proc in enumerate(procs):
        assert isinstance(proc["pid"], int) and proc["pid"] >= 0
        assert isinstance(proc["rss_mb"], float) and proc["rss_mb"] >= 0.0
        assert isinstance(proc["comm"], str) and len(proc["comm"]) > 0
        if idx > 0:
            assert procs[idx - 1]["rss_mb"] >= proc["rss_mb"]

    # Verify fallback from memory_pressure -Q to vm_stat when memory_pressure fails
    def fake_run(cmd: list[str], timeout: float = 5.0) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "sysctl":
            return subprocess.CompletedProcess(cmd, 0, "vm.swapusage: total = 4096.00M  used = 512.00M  free = 3584.00M", "")
        if cmd[0] == "memory_pressure":
            return subprocess.CompletedProcess(cmd, 1, "", "unavailable")
        return subprocess.CompletedProcess(cmd, 0, "Pages free: 200.\nPages active: 800.\n", "")

    monkeypatch.setattr(memory_mod, "_run_cmd", fake_run)
    fb = probe_memory()
    assert fb.pressure_source == "vm_stat"
    assert fb.memory_pressure_free_pct == 20.0
    assert fb.memory_pressure_level == "warn"
    assert (fb.swap_total_mb, fb.swap_used_mb, fb.swap_free_mb) == (4096.0, 512.0, 3584.0)


def test_parse_memory_pressure_and_vm_stat_and_negative_boundaries() -> None:
    mp_text = "The system has 17179869184.\nSystem-wide memory free percentage: 54%\n"
    assert parse_memory_pressure_output(mp_text) == 54.0
    assert parse_memory_pressure_output("System-wide memory free percentage: 12.5%") == 12.5

    for pct, expected in ((30.0, "normal"), (54.0, "normal"), (29.99, "warn"), (15.0, "warn"), (14.99, "critical"), (0.0, "critical"), (None, "unknown")):
        assert classify_memory_pressure(pct) == expected

    vm_text = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free: 1000.\nPages active: 2000.\nPages inactive: 1500.\n"
        "Pages speculative: 250.\nPages throttled: 0.\nPages wired down: 3000.\n"
        "Pages purgeable: 250.\nPages occupied by compressor: 2250.\n"
    )
    assert math.isclose(parse_vm_stat_free_pct(vm_text), 30.0, abs_tol=1e-9)

    ps_text = "  PID    RSS COMM\n  101  20480 Small App\n  202 102400 Big Helper (Renderer)\n  303   1023 NearOneMB\n"
    rows = parse_heavy_processes_output(ps_text, top_n=2)
    assert rows == [
        {"pid": 202, "rss_mb": 100.0, "comm": "Big Helper (Renderer)"},
        {"pid": 101, "rss_mb": 20.0, "comm": "Small App"},
    ]
    all_rows = parse_heavy_processes_output(ps_text, top_n=10)
    assert math.isclose(all_rows[2]["rss_mb"], 1023 / 1024.0, abs_tol=1e-12)
    assert fmt_trunc(all_rows[2]["rss_mb"], 2) == "0.99"

    for bad_mp in ("", "   ", "no pct", "System-wide memory free percentage: 105%", "System-wide memory free percentage: -1%"):
        with pytest.raises(ValueError):
            parse_memory_pressure_output(bad_mp)
    for bad_vm in ("", "Pages active: 100.", "Pages free: 0.\nPages active: 0."):
        with pytest.raises(ValueError):
            parse_vm_stat_free_pct(bad_vm)
    for bad_lvl in (-0.1, 100.1, float("nan"), True, "50"):
        with pytest.raises(ValueError):
            classify_memory_pressure(bad_lvl)  # type: ignore[arg-type]
    for bad_ps in ("", "WRONG HEADER\n1 2 foo", "PID RSS COMM\nnotint 100 foo", "PID RSS COMM\n10 -5 foo", "PID RSS COMM\n10 100"):
        with pytest.raises(ValueError):
            parse_heavy_processes_output(bad_ps)
    with pytest.raises(ValueError):
        parse_heavy_processes_output(ps_text, top_n=-1)


def test_parse_swapusage_units_and_negative_boundaries() -> None:
    assert parse_swapusage_output("vm.swapusage: total = 8192.00M  used = 7017.50M  free = 1174.50M  (encrypted)") == (8192.0, 7017.5, 1174.5)
    t1, u1, f1 = parse_swapusage_output("total = 2.00G  used = 512.00K  free = 1048576B")
    assert math.isclose(t1, 2048.0) and math.isclose(u1, 0.5) and math.isclose(f1, 1.0)
    t2, u2, f2 = parse_swapusage_output("total = 1.00T  used = 0.00m  free = 1.00t")
    assert math.isclose(t2, 1048576.0) and u2 == 0.0 and math.isclose(f2, 1048576.0)

    assert DEFAULT_SWAP_GROWTH_THRESHOLD_MB == 64.0
    assert harness.DEFAULT_SWAP_GROWTH_THRESHOLD_MB == 64.0
    assert harness.is_critical_memory_pressure is is_critical_memory_pressure

    # Default threshold (64.0 MB) tolerates small OS fluctuations, discards > 64.0 MB
    assert swap_grew(_mem(swap_used_mb=100.0), _mem(swap_used_mb=112.5)) is False
    assert swap_grew(_mem(swap_used_mb=100.0), _mem(swap_used_mb=164.0)) is False
    assert swap_grew(_mem(swap_used_mb=100.0), _mem(swap_used_mb=164.01)) is True
    assert swap_grew(_mem(swap_used_mb=100.0), _mem(swap_used_mb=100.0)) is False
    assert swap_grew(_mem(swap_used_mb=100.0), _mem(swap_used_mb=99.0)) is False

    # Custom threshold_mb=0.0 discards any positive growth
    assert swap_grew(_mem(swap_used_mb=100.0), _mem(swap_used_mb=100.5), threshold_mb=0.0) is True
    assert swap_grew(_mem(swap_used_mb=100.0), _mem(swap_used_mb=100.0), threshold_mb=0.0) is False

    # is_critical_memory_pressure
    assert is_critical_memory_pressure(_mem(free_pct=14.99)) is True
    assert is_critical_memory_pressure(_mem(free_pct=0.0)) is True
    assert is_critical_memory_pressure(_mem(free_pct=15.0)) is False
    assert is_critical_memory_pressure(_mem(free_pct=50.0)) is False
    assert is_critical_memory_pressure(_mem(free_pct=None)) is False

    for bad in (
        "",
        "vm.swapusage: total = 8192.00M  used = 100.00M",
        "vm.swapusage: total = 8192.00X  used = 0.00M  free = 0.00M",
        "vm.swapusage: total = -1.00M  used = 0.00M  free = 0.00M",
        "vm.swapusage: total = 1.00M total = 2.00M used = 0.00M free = 1.00M",
    ):
        with pytest.raises(ValueError):
            parse_swapusage_output(bad)
    for bad_thr in (-1.0, -0.001, float("nan"), float("inf"), float("-inf"), True, "64"):
        with pytest.raises(ValueError):
            swap_grew(_mem(), _mem(), threshold_mb=bad_thr)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        swap_grew("not_a_snapshot", _mem())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        is_critical_memory_pressure("not_a_snapshot")  # type: ignore[arg-type]


def test_swap_threshold_accepts_small_fluctuations_and_records_per_trial_raw_fields() -> None:
    # Small OS background swap fluctuations (<= 64 MB: +12.5 MB and exact +64.0 MB boundary)
    # must be ACCEPTED and raw swap/pressure recorded in every abba_trials entry.
    mem_seq = iter([
        _mem(52.0, 1000.0, ts="2026-01-01T00:00:00Z"),
        _mem(48.0, 1000.0, ts="2026-01-01T00:00:01Z"), _mem(45.5, 1012.5, ts="2026-01-01T00:00:02Z"),
        _mem(35.0, 1012.5, ts="2026-01-01T00:00:03Z"), _mem(22.0, 1076.5, ts="2026-01-01T00:00:04Z"),
        _mem(40.0, 1076.5, ts="2026-01-01T00:00:05Z"),
    ])
    res = run_abba_benchmark(
        lambda: None, lambda: None,
        arm_a_meta=_arm_meta("baseline"), arm_b_meta=_arm_meta("candidate"),
        warmup_iters=1, trials=2, inner_iters=1,
        probe_fn=lambda: _reading("nominal"),
        memory_probe_fn=lambda: next(mem_seq),
        heavy_processes_fn=_heavy_procs,
    )
    assert res["pass"] is True
    assert res["memory_report"]["discarded_swap_runs"] == []
    assert res["memory_report"]["swap_growth_threshold_mb"] == 64.0
    assert res["memory_report"]["discard_on_critical_memory_pressure"] is True
    assert res["config"]["swap_growth_threshold_mb"] == 64.0
    assert res["config"]["discard_on_critical_memory_pressure"] is True
    assert len(res["abba_trials"]) == 2

    t0, t1 = res["abba_trials"]
    assert t0["swap_used_mb_before"] == 1000.0
    assert t0["swap_used_mb_after"] == 1012.5
    assert t0["swap_delta_mb"] == 12.5
    assert t0["memory_pressure_free_pct_before"] == 48.0
    assert t0["memory_pressure_free_pct_after"] == 45.5
    assert t0["memory_pressure_level_before"] == "normal"
    assert t0["memory_pressure_level_after"] == "normal"

    assert t1["swap_used_mb_before"] == 1012.5
    assert t1["swap_used_mb_after"] == 1076.5
    assert t1["swap_delta_mb"] == 64.0
    assert t1["memory_pressure_free_pct_before"] == 35.0
    assert t1["memory_pressure_free_pct_after"] == 22.0
    assert t1["memory_pressure_level_before"] == "normal"
    assert t1["memory_pressure_level_after"] == "warn"
    validate_benchmark_result(res)


def test_swap_growth_discard_and_recovery() -> None:
    # pre_run ->
    # trial0 attempt1: swap +80.0 (> 64 MB, normal pressure) -> discard swap_growth_exceeded_threshold
    # trial0 attempt2: critical pressure (14.0%, 0 MB swap growth) -> discard critical_memory_pressure
    # trial0 attempt3: pre-trial critical (12.0%) + swap +70.0 + thermal serious -> discard both
    # trial0 attempt4: clean (+5.0 MB, normal) -> accept
    # trial1 attempt1: clean (swap shrank -5.0 MB, normal) -> accept
    # post_run
    mem_seq = iter([
        _mem(55.0, 1000.0, ts="2026-01-01T00:00:00Z"),
        _mem(40.0, 1000.0, ts="2026-01-01T00:00:01Z"), _mem(32.0, 1080.0, ts="2026-01-01T00:00:02Z"),
        _mem(25.0, 1080.0, ts="2026-01-01T00:00:03Z"), _mem(14.0, 1080.0, ts="2026-01-01T00:00:04Z"),
        _mem(12.0, 1080.0, ts="2026-01-01T00:00:05Z"), _mem(10.0, 1150.0, ts="2026-01-01T00:00:06Z"),
        _mem(45.0, 1150.0, ts="2026-01-01T00:00:07Z"), _mem(44.0, 1155.0, ts="2026-01-01T00:00:08Z"),
        _mem(48.0, 1155.0, ts="2026-01-01T00:00:09Z"), _mem(50.0, 1150.0, ts="2026-01-01T00:00:10Z"),
        _mem(50.0, 1150.0, ts="2026-01-01T00:00:11Z"),
    ])
    thermal_seq = iter([
        _reading("nominal", "2026-01-01T00:00:01Z"), _reading("nominal", "2026-01-01T00:00:02Z"),
        _reading("nominal", "2026-01-01T00:00:03Z"), _reading("nominal", "2026-01-01T00:00:04Z"),
        _reading("nominal", "2026-01-01T00:00:05Z"), _reading("serious", "2026-01-01T00:00:06Z"),
        _reading("nominal", "2026-01-01T00:00:07Z"), _reading("nominal", "2026-01-01T00:00:08Z"),
        _reading("nominal", "2026-01-01T00:00:09Z"), _reading("nominal", "2026-01-01T00:00:10Z"),
    ])
    sleeps: list[float] = []
    res = run_abba_benchmark(
        lambda: None, lambda: None,
        arm_a_meta=_arm_meta("baseline"), arm_b_meta=_arm_meta("candidate"),
        warmup_iters=1, trials=2, inner_iters=1, cooldown_seconds=0.1, max_swap_retries=5,
        probe_fn=lambda: next(thermal_seq), memory_probe_fn=lambda: next(mem_seq),
        heavy_processes_fn=_heavy_procs, sleep_fn=sleeps.append,
    )
    assert res["pass"] is True and len(res["arms"]["arm_a"]["raw_trial_ms"]) == 2
    assert sleeps == [0.1, 0.1, 0.1]
    assert res["pass_criteria"]["discarded_swap_trials"] == 3
    assert res["pass_criteria"]["discarded_trials"] == 1
    mem_rep = res["memory_report"]
    assert (mem_rep["swap_used_mb_before"], mem_rep["swap_used_mb_after"], mem_rep["swap_delta_mb"]) == (1000.0, 1150.0, 150.0)
    assert mem_rep["discarded_swap_runs"][0] == {
        "trial_index": 0, "arm": "abba_trial",
        "swap_used_mb_before": 1000.0, "swap_used_mb_after": 1080.0, "swap_delta_mb": 80.0,
        "swap_growth_threshold_mb": 64.0,
        "memory_pressure_free_pct_before": 40.0, "memory_pressure_free_pct_after": 32.0,
        "memory_pressure_level_before": "normal", "memory_pressure_level_after": "normal",
        "timestamp_utc": "2026-01-01T00:00:02Z", "reason": "swap_growth_exceeded_threshold",
    }
    assert mem_rep["discarded_swap_runs"][1]["swap_delta_mb"] == 0.0
    assert mem_rep["discarded_swap_runs"][1]["memory_pressure_level_after"] == "critical"
    assert mem_rep["discarded_swap_runs"][1]["reason"] == "critical_memory_pressure"
    assert mem_rep["discarded_swap_runs"][2]["swap_delta_mb"] == 70.0
    assert mem_rep["discarded_swap_runs"][2]["memory_pressure_level_before"] == "critical"
    assert mem_rep["discarded_swap_runs"][2]["reason"] == "swap_growth_and_critical_memory_pressure"
    assert len(res["thermal_report"]["discarded_throttled_runs"]) == 1
    assert res["abba_trials"][0]["swap_delta_mb"] == 5.0
    assert res["abba_trials"][1]["swap_delta_mb"] == -5.0
    validate_benchmark_result(res)

    # Custom swap_growth_threshold_mb=0.0 discards any positive swap growth (+1.0 MB)
    c1 = [100.0]
    res_zero_thr = run_abba_benchmark(
        lambda: None, lambda: None, arm_a_meta=_arm_meta("a"), arm_b_meta=_arm_meta("b"),
        warmup_iters=1, trials=2, inner_iters=1,
        swap_growth_threshold_mb=0.0, stop_after_first_swap_discard=True,
        probe_fn=lambda: _reading("nominal"),
        memory_probe_fn=lambda: _mem(40.0, (c1.__setitem__(0, c1[0] + 1.0) or c1[0])),
        heavy_processes_fn=_heavy_procs,
    )
    assert res_zero_thr["pass"] is False
    assert len(res_zero_thr["memory_report"]["discarded_swap_runs"]) == 1
    assert res_zero_thr["memory_report"]["discarded_swap_runs"][0]["swap_delta_mb"] == 1.0
    assert res_zero_thr["memory_report"]["discarded_swap_runs"][0]["swap_growth_threshold_mb"] == 0.0
    assert res_zero_thr["memory_report"]["discarded_swap_runs"][0]["reason"] == "swap_growth_exceeded_threshold"
    validate_benchmark_result(res_zero_thr)

    # discard_on_critical_memory_pressure=False accepts critical pressure when swap growth <= threshold
    res_ignore_crit = run_abba_benchmark(
        lambda: None, lambda: None, arm_a_meta=_arm_meta("a"), arm_b_meta=_arm_meta("b"),
        warmup_iters=1, trials=1, inner_iters=1,
        discard_on_critical_memory_pressure=False,
        probe_fn=lambda: _reading("nominal"),
        memory_probe_fn=lambda: _mem(10.0, 500.0),
        heavy_processes_fn=_heavy_procs,
    )
    assert res_ignore_crit["pass"] is True
    assert res_ignore_crit["memory_report"]["discarded_swap_runs"] == []
    assert res_ignore_crit["abba_trials"][0]["memory_pressure_level_after"] == "critical"
    validate_benchmark_result(res_ignore_crit)

    # max_swap_retries=2 cap on persistent critical memory pressure (0 MB swap growth)
    res_cap = run_abba_benchmark(
        lambda: None, lambda: None, arm_a_meta=_arm_meta("a"), arm_b_meta=_arm_meta("b"),
        warmup_iters=1, trials=2, inner_iters=1, max_swap_retries=2,
        probe_fn=lambda: _reading("nominal"),
        memory_probe_fn=lambda: _mem(10.0, 100.0),
        heavy_processes_fn=_heavy_procs,
    )
    assert res_cap["pass"] is False and len(res_cap["memory_report"]["discarded_swap_runs"]) == 3
    assert all(d["reason"] == "critical_memory_pressure" for d in res_cap["memory_report"]["discarded_swap_runs"])
    validate_benchmark_result(res_cap)

    # Negative boundary: invalid swap_growth_threshold_mb and discard_on_critical_memory_pressure
    for bad_thr in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="swap_growth_threshold_mb"):
            run_abba_benchmark(
                lambda: None, lambda: None, arm_a_meta=_arm_meta("a"), arm_b_meta=_arm_meta("b"),
                warmup_iters=1, trials=1, inner_iters=1,
                swap_growth_threshold_mb=bad_thr,  # type: ignore[arg-type]
                probe_fn=lambda: _reading("nominal"), memory_probe_fn=lambda: _mem(),
                heavy_processes_fn=_heavy_procs,
            )
    with pytest.raises(ValueError, match="discard_on_critical_memory_pressure"):
        run_abba_benchmark(
            lambda: None, lambda: None, arm_a_meta=_arm_meta("a"), arm_b_meta=_arm_meta("b"),
            warmup_iters=1, trials=1, inner_iters=1,
            discard_on_critical_memory_pressure=1,  # type: ignore[arg-type]
            probe_fn=lambda: _reading("nominal"), memory_probe_fn=lambda: _mem(),
            heavy_processes_fn=_heavy_procs,
        )


def test_memory_report_contract_validation_and_negative_mutations() -> None:
    valid_mem_report = {
        "method": MEMORY_METHOD,
        "swap_growth_threshold_mb": 64.0,
        "discard_on_critical_memory_pressure": True,
        "memory_pressure_free_pct_before": 54.0, "memory_pressure_free_pct_after": None,
        "memory_pressure_level_before": "normal", "memory_pressure_level_after": "unknown",
        "swap_total_mb_before": 8192.0, "swap_used_mb_before": 1000.0, "swap_free_mb_before": 7192.0,
        "swap_total_mb_after": 8192.0, "swap_used_mb_after": 1080.0, "swap_free_mb_after": 7112.0,
        "swap_delta_mb": 80.0,
        "discarded_swap_runs": [
            {
                "trial_index": 0, "arm": "abba_trial",
                "swap_used_mb_before": 1000.0, "swap_used_mb_after": 1080.0, "swap_delta_mb": 80.0,
                "swap_growth_threshold_mb": 64.0,
                "memory_pressure_free_pct_before": 54.0, "memory_pressure_free_pct_after": None,
                "memory_pressure_level_before": "normal", "memory_pressure_level_after": "unknown",
                "timestamp_utc": "2026-01-01T00:00:02Z", "reason": "swap_growth_exceeded_threshold",
            },
            {
                "trial_index": 1, "arm": "abba_trial",
                "swap_used_mb_before": 1080.0, "swap_used_mb_after": 1080.0, "swap_delta_mb": 0.0,
                "swap_growth_threshold_mb": 64.0,
                "memory_pressure_free_pct_before": 20.0, "memory_pressure_free_pct_after": 10.0,
                "memory_pressure_level_before": "warn", "memory_pressure_level_after": "critical",
                "timestamp_utc": "2026-01-01T00:00:04Z", "reason": "critical_memory_pressure",
            },
        ],
        "heavy_processes": [{"pid": 42, "rss_mb": 128.5, "comm": "python3"}],
    }
    validate_memory_report(valid_mem_report)
    mutations = [
        lambda m: m.__setitem__("method", "wrong"),
        lambda m: m.__setitem__("swap_growth_threshold_mb", -1.0),
        lambda m: m.__setitem__("discard_on_critical_memory_pressure", "yes"),
        lambda m: m.__setitem__("memory_pressure_level_before", "critical"),
        lambda m: m.__setitem__("memory_pressure_level_after", "normal"),
        lambda m: m.__setitem__("memory_pressure_free_pct_before", 101.0),
        lambda m: m.__setitem__("swap_used_mb_before", -1.0),
        lambda m: m.__setitem__("swap_delta_mb", 10.0),
        # Item 0 delta <= 64 MB and non-critical pressure -> must fail
        lambda m: (
            m["discarded_swap_runs"][0].__setitem__("swap_used_mb_after", 1050.0),
            m["discarded_swap_runs"][0].__setitem__("swap_delta_mb", 50.0),
        ),
        # Item 0 swap_delta_mb inconsistent with after - before
        lambda m: m["discarded_swap_runs"][0].__setitem__("swap_delta_mb", 80.5),
        # Item 1 pressure level inconsistent with pct
        lambda m: m["discarded_swap_runs"][1].__setitem__("memory_pressure_level_after", "normal"),
        # Item 0 invalid negative threshold
        lambda m: m["discarded_swap_runs"][0].__setitem__("swap_growth_threshold_mb", -5.0),
        lambda m: m["discarded_swap_runs"][0].__setitem__("arm", "bad_arm"),
        lambda m: m["heavy_processes"][0].__setitem__("pid", -1),
        lambda m: m["heavy_processes"][0].__setitem__("rss_mb", -5.0),
        lambda m: m["heavy_processes"][0].__setitem__("comm", ""),
        lambda m: m.pop("heavy_processes"),
    ]
    for mutate in mutations:
        broken = copy.deepcopy(valid_mem_report)
        mutate(broken)
        with pytest.raises(ValueError, match="."):
            validate_memory_report(broken)

    # Validate per-trial raw swap/pressure mutation rejection on full benchmark_result
    base_res = run_abba_benchmark(
        lambda: None, lambda: None, arm_a_meta=_arm_meta("a"), arm_b_meta=_arm_meta("b"),
        warmup_iters=1, trials=1, inner_iters=1,
        probe_fn=lambda: _reading("nominal"), memory_probe_fn=lambda: _mem(),
        heavy_processes_fn=_heavy_procs,
    )
    trial_mutations = [
        lambda r: r["abba_trials"][0].__setitem__("swap_delta_mb", 99.0),
        lambda r: r["abba_trials"][0].__setitem__("swap_used_mb_before", -1.0),
        lambda r: r["abba_trials"][0].__setitem__("memory_pressure_level_after", "critical"),
        lambda r: r["abba_trials"][0].pop("swap_delta_mb"),
        lambda r: r["config"].__setitem__("swap_growth_threshold_mb", -1.0),
        lambda r: r["config"].__setitem__("discard_on_critical_memory_pressure", 1),
    ]
    for mutate in trial_mutations:
        broken_res = copy.deepcopy(base_res)
        mutate(broken_res)
        with pytest.raises(ValueError, match="."):
            validate_benchmark_result(broken_res)


def test_markdown_includes_memory_pressure_swap_and_heavy_processes() -> None:
    mem_seq = iter([
        _mem(54.999, 7017.999, 8192.0, "2026-01-01T00:00:00Z"),
        _mem(29.999, 7017.999, 8192.0, "2026-01-01T00:00:01Z"),
        _mem(14.999, 7019.99899, 8192.0, "2026-01-01T00:00:02Z"),
        _mem(50.0, 7019.99899, 8192.0, "2026-01-01T00:00:03Z"),
        _mem(48.0, 7032.59799, 8192.0, "2026-01-01T00:00:04Z"),
        _mem(None, 7032.59799, 8192.0, "2026-01-01T00:00:05Z"),
    ])
    res = run_abba_benchmark(
        lambda: None, lambda: None,
        arm_a_meta=_arm_meta("baseline"), arm_b_meta=_arm_meta("candidate"),
        warmup_iters=1, trials=1, inner_iters=1,
        probe_fn=lambda: _reading("nominal"), memory_probe_fn=lambda: next(mem_seq),
        heavy_processes_fn=lambda: [
            {"pid": 32790, "rss_mb": 99.999, "comm": "language_server"},
            {"pid": 490, "rss_mb": 42.129, "comm": "Chrome | Helper"},
        ],
    )
    md = render_markdown(res)
    assert THERMAL_DISCLOSURE in md
    assert "## Memory Pressure, Swap & Heavy Processes" in md
    assert "**Swap Growth Discard Threshold (MB):** `64.00`" in md
    assert "**Discard on Critical Memory Pressure:** `True`" in md
    assert "**Max Observed Trial Swap Delta (Accepted Trials):** `12.59` MB" in md
    assert "12.60" not in md
    assert "54.99%" in md and "55.00%" not in md
    assert "7017.99" in md and "7018.00" not in md
    assert "99.99" in md and "100.00" not in md
    assert "`unknown`" in md and "2026-01-01T00:00:02Z" in md
    assert "| Trial Index | Arm | Swap Before (MB) | Swap After (MB) | Delta (MB) | Mem Pressure Before | Mem Pressure After | Reason | Timestamp (UTC) |" in md
    assert "`29.99%` (`warn`)" in md
    assert "`14.99%` (`critical`)" in md
    assert "`critical_memory_pressure`" in md
    assert "| PID | RSS (MB) | Process |" in md and "language_server" in md and r"Chrome \| Helper" in md
