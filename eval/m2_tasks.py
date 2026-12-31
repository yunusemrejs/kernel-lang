"""Task definitions, references, bootstrap CI, and perf predicates for M2 & Post-M3 eval."""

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
POST_M3_NEW_IDS = ("T07", "T08", "T09", "T10", "T11", "T12", "T13")
POST_M3_SUBSET_IDS = M1_SUBSET_IDS + POST_M3_NEW_IDS

POST_M3_DEFERRED_REASONS: dict[str, str] = {
    "T14": "Requires bitwise shift/mask operators (>>, &, 0xF) and sub-byte 4-bit nibble unpacking not yet in kernel-lang M3.",
    "T15": "Requires bitwise 4-bit nibble unpacking (>>, &) and quantized group matvec tiling not yet in kernel-lang M3.",
    "T16": "Requires mutable loop-carried online-softmax accumulators (m, l, O[D]) and GQA KV-head tiling; kernel-lang M3 has SSA-only let bindings.",
    "T17": "Requires simdgroup_mma 8x8 matrix-multiply-accumulate, 2D threadgroup tiles, and mutable loop-carried online-softmax accumulators.",
    "T18": "Requires simdgroup_mma 8x8 FP16 matrix-multiply-accumulate and 2D double-buffered threadgroup tiles.",
    "T19": "Requires simdgroup_mma 8x8 FP32 matrix-multiply-accumulate and 2D blocked threadgroup tiles.",
    "T20": "Requires per-thread sequential reduction with mutable scalar accumulator over small K inside an elementwise parallel block (M3 for/reduce_sum are threadgroup-cooperative).",
}

_MASK_CACHE: dict[int, mx.array] = {}


def load_prereg() -> dict[str, Any]:
    return json.loads(PREREG_PATH.read_text(encoding="utf-8"))


def load_prereg_tasks() -> dict[str, dict[str, Any]]:
    return {t["id"]: t for t in load_prereg()["tasks"]}


def task_output_count(task_id: str) -> int:
    return 2 if task_id == "T11" else 1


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


def _make_rope_cos_sin(seq_len: int, head_dim: int, offset: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
    """Generate exact [S, D/2] cos/sin tables matching MLX's mx.fast.rope basis trig."""
    half = head_dim // 2
    probe = mx.concatenate(
        [
            mx.ones((1, 1, seq_len, half), dtype=mx.float32),
            mx.zeros((1, 1, seq_len, half), dtype=mx.float32),
        ],
        axis=-1,
    )
    rot = mx.fast.rope(probe, dims=head_dim, traditional=False, base=10000.0, scale=1.0, offset=offset)
    cos_t = rot[0, 0, :, :half].astype(dtype)
    sin_t = rot[0, 0, :, half:].astype(dtype)
    mx.eval(cos_t, sin_t)
    return cos_t, sin_t


def _causal_mask(seq_len: int) -> mx.array:
    mask = _MASK_CACHE.get(seq_len)
    if mask is None:
        mask = mx.tril(mx.ones((seq_len, seq_len), dtype=mx.bool_))
        mx.eval(mask)
        _MASK_CACHE[seq_len] = mask
    return mask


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
    if task_id in ("T03", "T07"):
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
    if task_id == "T08":
        arrs = make_inputs(shape, dtype=dtype, seed=seed)
        return arrs, {"scale": 1.0 / math.sqrt(64.0)}
    if task_id == "T09":
        x, weight = make_inputs(shape, (shape[-1],), dtype=dtype, seed=seed)
        return (x, weight), {"eps": 1e-6}
    if task_id == "T10":
        x, weight, bias = make_inputs(shape, (shape[-1],), (shape[-1],), dtype=dtype, seed=seed)
        return (x, weight, bias), {"eps": 1e-5}
    if task_id == "T11":
        x, residual, weight = make_inputs(shape, shape, (shape[-1],), dtype=dtype, seed=seed)
        return (x, residual, weight), {"eps": 1e-6}
    if task_id in ("T12", "T13"):
        _, _, seq_len, head_dim = shape
        (x,) = make_inputs(shape, dtype=dtype, seed=seed)
        offset = 0
        cos_t, sin_t = _make_rope_cos_sin(seq_len, head_dim, offset, x.dtype)
        return (x, cos_t, sin_t), {"offset": offset}
    raise ValueError(f"Unsupported task_id: {task_id}")


def task_correctness_ref(
    task_id: str, inputs: tuple[mx.array, ...], scalars: dict[str, Any]
) -> mx.array | tuple[mx.array, ...]:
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
    if task_id == "T07":
        (x,) = inputs
        return mx.softmax(x.astype(mx.float32), axis=-1).astype(x.dtype)
    if task_id == "T08":
        (scores,) = inputs
        scale = float(scalars.get("scale", 1.0))
        mask = _causal_mask(int(scores.shape[-1]))
        return mx.softmax(mx.where(mask, scores.astype(mx.float32) * scale, -mx.inf), axis=-1).astype(scores.dtype)
    if task_id == "T09":
        x, weight = inputs
        eps = float(scalars.get("eps", 1e-6))
        return mx.fast.rms_norm(x, weight, eps)
    if task_id == "T10":
        x, weight, bias = inputs
        eps = float(scalars.get("eps", 1e-5))
        return mx.fast.layer_norm(x, weight, bias, eps)
    if task_id == "T11":
        x, residual, weight = inputs
        eps = float(scalars.get("eps", 1e-6))
        res = x + residual
        normed = mx.fast.rms_norm(res, weight, eps)
        return (normed, res)
    if task_id == "T12":
        x = inputs[0]
        offset = int(scalars.get("offset", 0))
        return mx.fast.rope(x, dims=int(x.shape[-1]), traditional=False, base=10000.0, scale=1.0, offset=offset)
    if task_id == "T13":
        x = inputs[0]
        offset = int(scalars.get("offset", 0))
        return mx.fast.rope(x, dims=int(x.shape[-1]), traditional=True, base=10000.0, scale=1.0, offset=offset)
    raise ValueError(f"Unsupported task_id: {task_id}")


def task_perf_ref(
    task_id: str, inputs: tuple[mx.array, ...], scalars: dict[str, Any]
) -> mx.array | tuple[mx.array, ...]:
    if task_id == "T01":
        return mx.add(inputs[0], inputs[1])
    if task_id == "T02":
        return nn.silu(inputs[0]) * inputs[1]
    if task_id == "T03":
        return nn.gelu_approx(inputs[0])
    if task_id == "T04":
        return mx.sum(inputs[0], axis=-1)
    if task_id == "T05":
        return mx.max(inputs[0], axis=-1)
    if task_id == "T06":
        eps = float(scalars.get("eps", 1e-6))
        return mx.sqrt(mx.sum(mx.square(inputs[0]), axis=-1) + eps)
    if task_id == "T07":
        return mx.softmax(inputs[0], axis=-1)
    if task_id == "T08":
        (scores,) = inputs
        scale = float(scalars.get("scale", 1.0))
        mask = _causal_mask(int(scores.shape[-1]))
        return mx.softmax(mx.where(mask, scores * scale, -mx.inf), axis=-1)
    if task_id == "T09":
        x, weight = inputs
        eps = float(scalars.get("eps", 1e-6))
        return mx.fast.rms_norm(x, weight, eps)
    if task_id == "T10":
        x, weight, bias = inputs
        eps = float(scalars.get("eps", 1e-5))
        return mx.fast.layer_norm(x, weight, bias, eps)
    if task_id == "T11":
        x, residual, weight = inputs
        eps = float(scalars.get("eps", 1e-6))
        res = x + residual
        normed = mx.fast.rms_norm(res, weight, eps)
        return (normed, res)
    if task_id == "T12":
        x = inputs[0]
        offset = int(scalars.get("offset", 0))
        return mx.fast.rope(x, dims=int(x.shape[-1]), traditional=False, base=10000.0, scale=1.0, offset=offset)
    if task_id == "T13":
        x = inputs[0]
        offset = int(scalars.get("offset", 0))
        return mx.fast.rope(x, dims=int(x.shape[-1]), traditional=True, base=10000.0, scale=1.0, offset=offset)
    raise ValueError(f"Unsupported task_id: {task_id}")


def task_perf_baseline_label(task_id: str) -> str:
    return {
        "T01": "mlx_native: mx.add(a, b)",
        "T02": "mlx_unfused_eager: nn.silu(gate) * up",
        "T03": "mlx_native: nn.gelu_approx(x)",
        "T04": "mlx_native: mx.sum(x, axis=-1)",
        "T05": "mlx_native: mx.max(x, axis=-1)",
        "T06": "mlx_native: mx.sqrt(mx.sum(mx.square(x), axis=-1) + eps)",
        "T07": "mlx_native: mx.softmax(x, axis=-1)",
        "T08": "mlx_unfused: mx.softmax(mx.where(tril, scores * scale, -inf), axis=-1)",
        "T09": "mlx_native: mx.fast.rms_norm(x, weight, eps)",
        "T10": "mlx_native: mx.fast.layer_norm(x, weight, bias, eps)",
        "T11": "mlx_unfused: res = x + residual; (mx.fast.rms_norm(res, weight, eps), res)",
        "T12": "mlx_native: mx.fast.rope(x, dims=D, traditional=False, offset=offset)",
        "T13": "mlx_native: mx.fast.rope(x, dims=D, traditional=True, offset=offset)",
    }[task_id]


def task_m_min_bytes(task_id: str, shape: tuple[int, ...], dtype: str) -> int:
    bpe = DTYPE_BYTES[dtype]
    numel = math.prod(shape)
    if task_id in ("T01", "T02"):
        return 3 * numel * bpe
    if task_id in ("T03", "T07", "T08"):
        return 2 * numel * bpe
    if task_id in ("T04", "T05", "T06"):
        m = numel // shape[-1]
        return (numel + m) * bpe
    if task_id == "T09":
        return (2 * numel + shape[-1]) * bpe
    if task_id == "T10":
        return (2 * numel + 2 * shape[-1]) * bpe
    if task_id == "T11":
        return (4 * numel + shape[-1]) * bpe
    if task_id in ("T12", "T13"):
        _, _, s, d = shape
        return (2 * numel + s * d) * bpe
    raise ValueError(f"Unsupported task_id: {task_id}")


def task_reduction_k_for_tol(task_id: str, shape: tuple[int, ...]) -> int | None:
    if task_id in ("T04", "T06", "T07", "T08", "T09", "T10", "T11"):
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
        elif task_id in ("T03", "T04", "T05", "T06", "T12", "T13"):
            if cand_bfu < 65.0:
                reasons.append(f"BFU {cand_bfu:.2f}% < 65.0%")
        elif task_id in ("T07", "T08"):
            if cand_bfu < 60.0:
                reasons.append(f"BFU {cand_bfu:.2f}% < 60.0%")
        elif task_id == "T09":
            if cand_bfu < 65.0:
                reasons.append(f"BFU {cand_bfu:.2f}% < 65.0%")
            if paired_pct > 10.0:
                reasons.append(f"paired_diff {paired_pct:.2f}% > +10.0% vs mx.fast.rms_norm")
        elif task_id == "T10":
            if cand_bfu < 60.0:
                reasons.append(f"BFU {cand_bfu:.2f}% < 60.0%")
            if paired_pct > 10.0:
                reasons.append(f"paired_diff {paired_pct:.2f}% > +10.0% vs mx.fast.layer_norm")
        elif task_id == "T11":
            if cand_bfu < 65.0:
                reasons.append(f"BFU {cand_bfu:.2f}% < 65.0%")
            if speedup < 1.15:
                reasons.append(f"speedup {speedup:.3f}x < 1.15x over unfused residual+rmsnorm")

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
