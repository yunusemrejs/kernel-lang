"""Comprehensive unit and boundary tests for kernel-lang benchmark harness."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import stat
import pytest

from harness.bench import (
    CONTRACT_VERSION,
    collect_versions,
    get_git_commit,
    load_machine_info,
    run_abba_benchmark,
)
from harness.contract import load_and_validate_contract, validate_benchmark_result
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
# 4. Contract v0.1 validation & negative boundary tests
# ---------------------------------------------------------------------------


def test_contract_validation_and_negative_mutations(tmp_path: Path) -> None:
    contract = load_and_validate_contract()
    assert contract["version"] == CONTRACT_VERSION

    # Wrong version in contract file
    bad_contract_file = tmp_path / "bad_contract.json"
    bad_contract_file.write_text(json.dumps({"version": "0.2"}), encoding="utf-8")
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
    )
    validate_benchmark_result(valid_res, contract)

    # Mutations that MUST all fail validation
    mutations = [
        lambda r: r.__setitem__("contract_version", "0.2"),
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
