"""Task definitions, references, bootstrap CI, and perf predicates for M2 eval."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from kernels.baselines import make_inputs

REPO_ROOT = Path(__file__).resolve().parent.parent
PREREG_PATH = REPO_ROOT / "eval" / "preregistration.json"
M1_PRO_DRAM_PEAK_GB_S = 200.0
DTYPE_BYTES = {"fp32": 4, "f32": 4, "fp16": 2, "f16": 2, "bf16": 2}
M1_SUBSET_IDS = ("T01", "T02", "T03", "T04", "T05", "T06")


def load_prereg() -> dict[str, Any]:
    return json.loads(PREREG_PATH.read_text(encoding="utf-8"))


def load_prereg_tasks() -> dict[str, dict[str, Any]]:
    return {t["id"]: t for t in load_prereg()["tasks"]}


def capture_raw_mem_cmds() -> dict[str, Any]:
    """Capture verbatim stdout of `memory_pressure -Q` and `sysctl vm.swapusage`."""
    out: dict[str, Any] = {}
    for key, cmd in (
        ("memory_pressure_q", ["memory_pressure", "-Q"]),
        ("sysctl_vm_swapusage", ["sysctl", "vm.swapusage"]),
    ):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=5.0)
            out[key] = {
                "returncode": proc.returncode,
                "stdout": proc.stdout.strip(),
                "stderr": proc.stderr.strip(),
            }
        except Exception as exc:
            out[key] = {"returncode": -1, "stdout": "", "stderr": str(exc)}
    return out


def bootstrap_paired_ci_95(
    arm_a_ms: list[float],
    arm_b_ms: list[float],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic paired bootstrap 95% CI on (B - A) matching preregistration."""
    n = len(arm_a_ms)
    if n == 0 or len(arm_b_ms) != n:
        return {
            "method": "paired_bootstrap_95_percentile",
            "n_resamples": n_resamples,
            "seed": seed,
            "n": n,
            "mean_diff_ms": 0.0,
            "mean_diff_ci_95_low_ms": 0.0,
            "mean_diff_ci_95_high_ms": 0.0,
            "median_diff_ms": 0.0,
            "median_diff_ci_95_low_ms": 0.0,
            "median_diff_ci_95_high_ms": 0.0,
            "pct_diff_mean_ci_95_low": 0.0,
            "pct_diff_mean_ci_95_high": 0.0,
            "pct_diff_median_ci_95_low": 0.0,
            "pct_diff_median_ci_95_high": 0.0,
        }
    a = np.asarray(arm_a_ms, dtype=np.float64)
    b = np.asarray(arm_b_ms, dtype=np.float64)
    diffs = b - a
    base_med = float(np.median(a))
    scale = (100.0 / base_med) if base_med != 0.0 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_diffs = diffs[idx]
    boot_means = np.mean(boot_diffs, axis=1)
    boot_medians = np.median(boot_diffs, axis=1)

    m_lo, m_hi = np.percentile(boot_means, [2.5, 97.5])
    med_lo, med_hi = np.percentile(boot_medians, [2.5, 97.5])

    return {
        "method": "paired_bootstrap_95_percentile",
        "n_resamples": n_resamples,
        "seed": seed,
        "n": n,
        "mean_diff_ms": float(np.mean(diffs)),
        "mean_diff_ci_95_low_ms": float(m_lo),
        "mean_diff_ci_95_high_ms": float(m_hi),
        "median_diff_ms": float(np.median(diffs)),
        "median_diff_ci_95_low_ms": float(med_lo),
        "median_diff_ci_95_high_ms": float(med_hi),
        "pct_diff_mean_ci_95_low": float(m_lo * scale),
        "pct_diff_mean_ci_95_high": float(m_hi * scale),
        "pct_diff_median_ci_95_low": float(med_lo * scale),
        "pct_diff_median_ci_95_high": float(med_hi * scale),
    }


def make_task_inputs(
    task_id: str,
    shape: tuple[int, ...],
    dtype: str,
    *,
    seed: int = 0,
    all_negative: bool = False,
) -> tuple[tuple[mx.array, ...], dict[str, Any]]:
    if task_id in ("T01", "T02"):
        return make_inputs(shape, shape, dtype=dtype, seed=seed), {}
    if task_id == "T03":
        return make_inputs(shape, dtype=dtype, seed=seed), {}
    if task_id == "T04":
        return make_inputs(shape, dtype=dtype, seed=seed, scale=1.0 / math.sqrt(shape[-1])), {}
    if task_id == "T05":
        arrs = make_inputs(shape, dtype=dtype, seed=seed)
        if all_negative:
            x = -(mx.abs(arrs[0]) + mx.array(1.0, dtype=arrs[0].dtype))
            mx.eval(x)
            return (x,), {}
        return arrs, {}
    if task_id == "T06":
        arrs = make_inputs(shape, dtype=dtype, seed=seed, scale=1.0 / math.sqrt(shape[-1]))
        return arrs, {"eps": 1e-6}
    raise ValueError(f"Unsupported M2 subset task_id: {task_id}")


def task_correctness_ref(task_id: str, inputs: tuple[mx.array, ...], scalars: dict[str, Any]) -> mx.array:
    if task_id == "T01":
        return mx.add(inputs[0], inputs[1])
    if task_id == "T02":
        gate, up = inputs
        g32 = gate.astype(mx.float32)
        u32 = up.astype(mx.float32)
        return (g32 * mx.sigmoid(g32) * u32).astype(gate.dtype)
    if task_id == "T03":
        (x,) = inputs
        return nn.gelu_approx(x.astype(mx.float32)).astype(x.dtype)
    if task_id == "T04":
        (x,) = inputs
        return mx.sum(x.astype(mx.float32), axis=-1).astype(x.dtype)
    if task_id == "T05":
        return mx.max(inputs[0], axis=-1)
    if task_id == "T06":
        (x,) = inputs
        eps = float(scalars.get("eps", 1e-6))
        return mx.sqrt(mx.sum(mx.square(x.astype(mx.float32)), axis=-1) + eps).astype(x.dtype)
    raise ValueError(f"Unsupported task_id: {task_id}")


def task_perf_ref(task_id: str, inputs: tuple[mx.array, ...], scalars: dict[str, Any]) -> mx.array:
    if task_id == "T01":
        return mx.add(inputs[0], inputs[1])
    if task_id == "T02":
        # Preregistered: ">= 1.25x over unfused eager MLX" (5*M*D vs 3*M*D bytes)
        return nn.silu(inputs[0]) * inputs[1]
    if task_id == "T03":
        return nn.gelu_approx(inputs[0])
    if task_id == "T04":
        # Native MLX baseline matching M1 corrected baseline
        return mx.sum(inputs[0], axis=-1)
    if task_id == "T05":
        return mx.max(inputs[0], axis=-1)
    if task_id == "T06":
        eps = float(scalars.get("eps", 1e-6))
        return mx.sqrt(mx.sum(mx.square(inputs[0]), axis=-1) + eps)
    raise ValueError(f"Unsupported task_id: {task_id}")


def task_perf_baseline_label(task_id: str) -> str:
    return {
        "T01": "mlx_native: mx.add(a, b)",
        "T02": "mlx_unfused_eager: nn.silu(gate) * up",
        "T03": "mlx_native: nn.gelu_approx(x)",
        "T04": "mlx_native: mx.sum(x, axis=-1)",
        "T05": "mlx_native: mx.max(x, axis=-1)",
        "T06": "mlx_native: mx.sqrt(mx.sum(mx.square(x), axis=-1) + eps)",
    }[task_id]


def task_m_min_bytes(task_id: str, shape: tuple[int, ...], dtype: str) -> int:
    bpe = DTYPE_BYTES[dtype]
    numel = 1
    for d in shape:
        numel *= d
    if task_id in ("T01", "T02"):
        return 3 * numel * bpe
    if task_id == "T03":
        return 2 * numel * bpe
    if task_id in ("T04", "T05", "T06"):
        m = numel // shape[-1]
        return (numel + m) * bpe
    raise ValueError(f"Unsupported task_id: {task_id}")


def task_reduction_k_for_tol(task_id: str, shape: tuple[int, ...]) -> int | None:
    if task_id in ("T04", "T06"):
        return int(shape[-1])
    return None


def evaluate_task_perf_pass(
    task_id: str,
    task_spec: dict[str, Any],
    benchmarks: list[dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    """Evaluate preregistered perf pass predicate on the largest (DRAM-bound) benchmark shape per dtype."""
    primary_shape = list(task_spec["shapes"]["benchmark"][-1])
    required_dtypes = list(task_spec["dtypes"])
    by_key = {(b["dtype"], tuple(b["shape"])): b for b in benchmarks}

    checks: list[dict[str, Any]] = []
    all_ok = True
    for dt in required_dtypes:
        rec = by_key.get((dt, tuple(primary_shape)))
        if rec is None:
            all_ok = False
            checks.append(
                {
                    "dtype": dt,
                    "shape": primary_shape,
                    "passed": False,
                    "reason": "missing_benchmark_record",
                }
            )
            continue

        br = rec["bench_result"]
        valid_trials = int(br["pass_criteria"]["valid_trials"])
        min_trials = int(br["pass_criteria"]["min_valid_trials"])
        cand_bfu = float(rec["roofline"]["candidate_bfu_pct"])
        paired_pct = float(br["stats"]["paired_diff"]["pct_diff"])
        a_med = float(br["stats"]["arm_a"]["median"])
        b_med = float(br["stats"]["arm_b"]["median"])
        speedup = (a_med / b_med) if b_med > 0 else 0.0

        reasons: list[str] = []
        if valid_trials < min_trials:
            reasons.append(f"valid_trials={valid_trials} < min_valid_trials={min_trials}")

        if task_id == "T01":
            if cand_bfu < 70.0:
                reasons.append(f"BFU {cand_bfu:.2f}% < 70.0%")
            if paired_pct > 5.0:
                reasons.append(f"paired_diff {paired_pct:.2f}% > +5.0% vs native mx.add")
        elif task_id == "T02":
            if cand_bfu < 70.0:
                reasons.append(f"BFU {cand_bfu:.2f}% < 70.0%")
            if speedup < 1.25:
                reasons.append(f"speedup {speedup:.3f}x < 1.25x over unfused eager MLX")
        elif task_id in ("T03", "T04", "T05", "T06"):
            if cand_bfu < 65.0:
                reasons.append(f"BFU {cand_bfu:.2f}% < 65.0%")

        ok = len(reasons) == 0
        if not ok:
            all_ok = False
        checks.append(
            {
                "dtype": dt,
                "shape": primary_shape,
                "passed": ok,
                "candidate_bfu_pct": cand_bfu,
                "paired_diff_pct": paired_pct,
                "speedup_vs_arm_a": speedup,
                "valid_trials": valid_trials,
                "reasons": reasons,
            }
        )

    return all_ok, {
        "primary_benchmark_shape": primary_shape,
        "required_dtypes": required_dtypes,
        "checks": checks,
    }
