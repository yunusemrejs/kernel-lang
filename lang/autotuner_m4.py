"""M4 dense GEMM autotuner and exhaustive-grid verifier for Apple Silicon Metal (Contract v0.2)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import statistics
import time
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np

from harness.contract import load_and_validate_contract
from harness.memory import (
    DEFAULT_SWAP_GROWTH_THRESHOLD_MB,
    MemorySnapshot,
    probe_memory,
    snapshot_heavy_processes,
    swap_grew,
)
from harness.stats import fmt_trunc
from harness.thermal import (
    THERMAL_DISCLOSURE,
    ThermalReading,
    is_throttled,
    max_thermal_state,
    probe_thermal,
)
from kernels.baselines import check_allclose, ensure_metal_device
from lang.codegen_m4 import (
    DEFAULT_GEMM_TUNE_CONFIG,
    GemmTuneConfig,
    build_gemm_search_space,
)
from lang.codegen_msl import MlxMetalKernelArtifact

M1_PRO_FP16_PEAK_TFLOPS = 5.3
M1_PRO_DRAM_PEAK_GB_S = 200.0


@dataclass(frozen=True)
class GemmConfigEval:
    """Single GEMM config timing, roofline, and correctness evaluation record."""

    config: GemmTuneConfig
    median_ms: float
    mean_ms: float
    std_ms: float
    trials_ms: tuple[float, ...]
    tflops: float
    mfu_pct: float
    gb_s: float
    bfu_pct: float
    correctness_passed: bool
    max_abs_err: float
    thermal_state: str
    discarded_thermal_trials: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "label": self.config.label(),
            "median_ms": self.median_ms,
            "mean_ms": self.mean_ms,
            "std_ms": self.std_ms,
            "trials_ms": list(self.trials_ms),
            "tflops": self.tflops,
            "mfu_pct": self.mfu_pct,
            "gb_s": self.gb_s,
            "bfu_pct": self.bfu_pct,
            "correctness_passed": self.correctness_passed,
            "max_abs_err": self.max_abs_err,
            "thermal_state": self.thermal_state,
            "discarded_thermal_trials": self.discarded_thermal_trials,
        }


def _snapshot_to_dict(snap: MemorySnapshot) -> dict[str, Any]:
    return {
        "memory_pressure_free_pct": snap.memory_pressure_free_pct,
        "memory_pressure_level": snap.memory_pressure_level,
        "swap_total_mb": snap.swap_total_mb,
        "swap_used_mb": snap.swap_used_mb,
        "swap_free_mb": snap.swap_free_mb,
        "timestamp_utc": snap.timestamp_utc,
        "pressure_source": snap.pressure_source,
    }


class GemmConfigEvaluator:
    """Compiles, verifies, and benchmarks GemmTuneConfig candidates on Apple Silicon Metal."""

    def __init__(
        self,
        artifact: MlxMetalKernelArtifact,
        a: mx.array,
        b: mx.array,
        expected_np: np.ndarray,
        *,
        dtype: str,
        max_allowed_thermal_state: str = "nominal",
        max_thermal_retries: int = 5,
        thermal_probe_fn: Callable[[], ThermalReading] | None = None,
    ) -> None:
        ensure_metal_device()
        self.artifact = artifact
        self.a = a
        self.b = b
        self.expected_np = expected_np
        self.dtype = dtype
        self.m = int(a.shape[0])
        self.k = int(a.shape[1])
        self.n = int(b.shape[1])
        self.flops = 2 * self.m * self.n * self.k
        bpe = 4 if dtype in ("fp32", "f32") else 2
        self.m_min_bytes = (self.m * self.k + self.k * self.n + self.m * self.n) * bpe
        self.max_allowed_thermal_state = max_allowed_thermal_state
        self.max_thermal_retries = max_thermal_retries
        self.thermal_probe_fn = thermal_probe_fn or probe_thermal
        self.contract = load_and_validate_contract()

        self._compiled: dict[GemmTuneConfig, tuple[Any, dict[str, Any]]] = {}
        self._verified: dict[GemmTuneConfig, tuple[bool, float]] = {}

    def _get_compiled(self, cfg: GemmTuneConfig) -> tuple[Any, dict[str, Any]]:
        if cfg not in self._compiled:
            cfg.validate(self.dtype)
            art = self.artifact.with_gemm_config(cfg)
            kern = art.build_mlx_kernel()
            launch = art.resolve_launch([self.a, self.b])
            self._compiled[cfg] = (kern, launch)
        return self._compiled[cfg]

    def verify_correctness(self, cfg: GemmTuneConfig) -> tuple[bool, float]:
        if cfg in self._verified:
            return self._verified[cfg]
        kern, launch = self._get_compiled(cfg)
        out = kern(**launch)[0]
        mx.eval(out)
        chk = check_allclose(
            out,
            self.expected_np,
            self.dtype,
            self.contract,
            reduction_k=self.k,
        )
        res = (bool(chk.passed), float(chk.max_abs_err))
        self._verified[cfg] = res
        return res

    def time_one_trial(
        self,
        cfg: GemmTuneConfig,
        *,
        inner_iters: int = 3,
        warmup_batches: int = 0,
    ) -> tuple[float, str, int]:
        kern, launch = self._get_compiled(cfg)
        for _ in range(warmup_batches):
            warm = [kern(**launch)[0] for _ in range(inner_iters)]
            mx.eval(*warm)
            warm.clear()

        discarded = 0
        retries = 0
        observed: list[str] = []
        while True:
            before = self.thermal_probe_fn()
            observed.append(before.thermal_state)
            if is_throttled(before, self.max_allowed_thermal_state):
                discarded += 1
                retries += 1
                if retries > self.max_thermal_retries:
                    raise RuntimeError(f"Thermal retries exhausted for GEMM config {cfg.label()}")
                time.sleep(0.25)
                continue

            t0 = time.perf_counter_ns()
            pending = [kern(**launch)[0] for _ in range(inner_iters)]
            mx.eval(*pending)
            t1 = time.perf_counter_ns()
            pending.clear()

            after = self.thermal_probe_fn()
            observed.append(after.thermal_state)
            if is_throttled(after, self.max_allowed_thermal_state):
                discarded += 1
                retries += 1
                if retries > self.max_thermal_retries:
                    raise RuntimeError(f"Thermal retries exhausted for GEMM config {cfg.label()}")
                time.sleep(0.25)
                continue

            ms = (t1 - t0) / (inner_iters * 1_000_000.0)
            return ms, max_thermal_state(observed), discarded

    def build_record(
        self,
        cfg: GemmTuneConfig,
        samples: Sequence[float],
        observed: Sequence[str],
        discarded: int,
        *,
        correctness_passed: bool,
        max_abs_err: float,
    ) -> GemmConfigEval:
        if not correctness_passed or not samples:
            return GemmConfigEval(
                config=cfg,
                median_ms=float("inf"),
                mean_ms=float("inf"),
                std_ms=float("inf"),
                trials_ms=(),
                tflops=0.0,
                mfu_pct=0.0,
                gb_s=0.0,
                bfu_pct=0.0,
                correctness_passed=False,
                max_abs_err=max_abs_err,
                thermal_state=max_thermal_state(observed) if observed else "nominal",
                discarded_thermal_trials=discarded,
            )
        med = float(statistics.median(samples))
        mean = float(statistics.fmean(samples))
        std = float(statistics.stdev(samples)) if len(samples) >= 2 else 0.0
        tflops = (self.flops / (med * 1e-3)) / 1e12 if med > 0 else 0.0
        mfu_pct = (tflops / M1_PRO_FP16_PEAK_TFLOPS) * 100.0
        gb_s = (self.m_min_bytes / (med * 1e-3)) / 1e9 if med > 0 else 0.0
        bfu_pct = (gb_s / M1_PRO_DRAM_PEAK_GB_S) * 100.0
        return GemmConfigEval(
            config=cfg,
            median_ms=med,
            mean_ms=mean,
            std_ms=std,
            trials_ms=tuple(samples),
            tflops=tflops,
            mfu_pct=mfu_pct,
            gb_s=gb_s,
            bfu_pct=bfu_pct,
            correctness_passed=True,
            max_abs_err=max_abs_err,
            thermal_state=max_thermal_state(observed) if observed else "nominal",
            discarded_thermal_trials=discarded,
        )

    def evaluate(
        self,
        cfg: GemmTuneConfig,
        *,
        warmup_iters: int = 1,
        trials: int = 3,
        inner_iters: int = 3,
    ) -> GemmConfigEval:
        ok, max_err = self.verify_correctness(cfg)
        if not ok:
            th = self.thermal_probe_fn()
            return self.build_record(
                cfg, (), [th.thermal_state], 0, correctness_passed=False, max_abs_err=max_err
            )
        samples: list[float] = []
        observed: list[str] = []
        disc_total = 0
        for t_idx in range(trials):
            ms, th_s, disc = self.time_one_trial(
                cfg,
                inner_iters=inner_iters,
                warmup_batches=warmup_iters if t_idx == 0 else 0,
            )
            samples.append(ms)
            observed.append(th_s)
            disc_total += disc
        return self.build_record(
            cfg, samples, observed, disc_total, correctness_passed=True, max_abs_err=max_err
        )

    def evaluate_interleaved(
        self,
        configs: Sequence[GemmTuneConfig],
        *,
        warmup_iters: int = 1,
        trials: int = 5,
        inner_iters: int = 3,
        shuffle_seed: int = 42,
    ) -> list[GemmConfigEval]:
        rng = random.Random(shuffle_seed)
        valid_cfgs: list[GemmTuneConfig] = []
        corr_map: dict[GemmTuneConfig, tuple[bool, float]] = {}
        samples_map: dict[GemmTuneConfig, list[float]] = {c: [] for c in configs}
        states_map: dict[GemmTuneConfig, list[str]] = {c: [] for c in configs}
        disc_map: dict[GemmTuneConfig, int] = {c: 0 for c in configs}

        for cfg in configs:
            ok, max_err = self.verify_correctness(cfg)
            corr_map[cfg] = (ok, max_err)
            if ok:
                valid_cfgs.append(cfg)
                kern, launch = self._get_compiled(cfg)
                for _ in range(warmup_iters):
                    warm = [kern(**launch)[0] for _ in range(inner_iters)]
                    mx.eval(*warm)
                    warm.clear()
            else:
                states_map[cfg].append(self.thermal_probe_fn().thermal_state)

        for _ in range(trials):
            order = list(valid_cfgs)
            rng.shuffle(order)
            for cfg in order:
                ms, th_s, disc = self.time_one_trial(cfg, inner_iters=inner_iters, warmup_batches=0)
                samples_map[cfg].append(ms)
                states_map[cfg].append(th_s)
                disc_map[cfg] += disc

        return [
            self.build_record(
                cfg,
                samples_map[cfg],
                states_map[cfg],
                disc_map[cfg],
                correctness_passed=corr_map[cfg][0],
                max_abs_err=corr_map[cfg][1],
            )
            for cfg in configs
        ]


def autotune_gemm(
    eval_fn: Callable[[GemmTuneConfig, int, int, int], GemmConfigEval],
    configs: Sequence[GemmTuneConfig],
    *,
    default_config: GemmTuneConfig = DEFAULT_GEMM_TUNE_CONFIG,
    stage1_warmup: int = 1,
    stage1_trials: int = 3,
    stage1_inner_iters: int = 3,
    confirm_top_k: int = 4,
    confirm_warmup: int = 1,
    confirm_trials: int = 5,
    confirm_inner_iters: int = 4,
    batch_eval_fn: Callable[[Sequence[GemmTuneConfig], int, int, int], list[GemmConfigEval]] | None = None,
    memory_probe_fn: Callable[[], MemorySnapshot] | None = None,
    heavy_processes_fn: Callable[[], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Two-stage Multi-Basin Factorized Coordinate Search + Top-K Confirmation Racing for GEMM tiles.

    Stage 1a: Screen all unique `(bm, bn, wm, wn)` tile layouts at a single anchor `(bk=16, double_buffer=False)`
              plus the default config.
    Stage 1b: On the top-3 winning tile layouts, sweep `(bk, double_buffer)` combinations (respecting 32 KB SRAM).
    Stage 2: Interleaved confirmation race among the top-K Stage 1 candidates.
    Evaluates ~40-55% of the exhaustive grid while capturing non-separable tile x BK x double-buffer coupling.
    """
    cfg_list = list(configs)
    if not cfg_list:
        raise ValueError("GEMM autotuner search space must be non-empty")
    if default_config not in cfg_list:
        raise ValueError(f"default_config {default_config} must belong to search space")

    mem_probe = memory_probe_fn or probe_memory
    heavy_probe = heavy_processes_fn or snapshot_heavy_processes
    mem_before = mem_probe()
    heavy_procs = heavy_probe()
    t_start = time.perf_counter()

    stage1_cache: dict[GemmTuneConfig, GemmConfigEval] = {}
    eval_trace: list[dict[str, Any]] = []

    def _probe(cfg: GemmTuneConfig, phase: str) -> GemmConfigEval:
        if cfg in stage1_cache:
            return stage1_cache[cfg]
        ev = eval_fn(cfg, stage1_warmup, stage1_trials, stage1_inner_iters)
        stage1_cache[cfg] = ev
        rec = ev.to_dict()
        rec["phase"] = phase
        eval_trace.append(rec)
        return ev

    # 1. Always evaluate default baseline first
    default_ev = _probe(default_config, "default")

    # Group valid search-space configs by tile layout (bm, bn, wm, wn)
    by_layout: dict[tuple[int, int, int, int], list[GemmTuneConfig]] = {}
    for c in cfg_list:
        key = (c.bm, c.bn, c.wm, c.wn)
        by_layout.setdefault(key, []).append(c)

    # 1a. Anchor probe: one representative per unique (bm, bn, wm, wn) layout (prefer bk=16, sb, sw=4)
    layout_scores: list[tuple[tuple[int, int, int, int], GemmConfigEval]] = []
    for lkey, lcfgs in by_layout.items():
        # Pick anchor: smallest bk, single-buffered, highest swizzle
        anchor = min(lcfgs, key=lambda c: (c.double_buffer, c.bk, -c.swizzle))
        ev = _probe(anchor, "stage1a_layout_anchor")
        layout_scores.append((lkey, ev))

    layout_scores.sort(key=lambda pair: pair[1].median_ms)
    # 1b. Expand top-3 layouts across (bk, double_buffer)
    top_layouts = [lkey for lkey, _ in layout_scores[: min(3, len(layout_scores))]]
    for lkey in top_layouts:
        for c in by_layout[lkey]:
            _probe(c, "stage1b_bk_dbl_sweep")

    valid_stage1 = [ev for ev in stage1_cache.values() if ev.correctness_passed and math.isfinite(ev.median_ms)]
    if not valid_stage1:
        raise RuntimeError("GEMM autotuner found zero correct configurations")
    valid_stage1.sort(key=lambda ev: ev.median_ms)
    top_k = valid_stage1[: max(1, min(confirm_top_k, len(valid_stage1)))]

    # Stage 2: Confirmation racing (interleaved when batch_eval_fn provided)
    if batch_eval_fn is not None:
        confirm_evals = batch_eval_fn(
            [cand.config for cand in top_k],
            confirm_warmup,
            confirm_trials,
            confirm_inner_iters,
        )
    else:
        confirm_evals = [
            eval_fn(cand.config, confirm_warmup, confirm_trials, confirm_inner_iters)
            for cand in top_k
        ]

    valid_confirm = [ev for ev in confirm_evals if ev.correctness_passed and math.isfinite(ev.median_ms)]
    if not valid_confirm:
        raise RuntimeError("All GEMM top-K confirmation candidates failed correctness")
    winner = min(valid_confirm, key=lambda ev: ev.median_ms)

    elapsed_s = time.perf_counter() - t_start
    mem_after = mem_probe()
    swap_delta_mb = mem_after.swap_used_mb - mem_before.swap_used_mb
    swap_flagged = swap_grew(mem_before, mem_after, threshold_mb=DEFAULT_SWAP_GROWTH_THRESHOLD_MB)

    all_th = [ev.thermal_state for ev in stage1_cache.values()] + [ev.thermal_state for ev in confirm_evals]
    total_disc = sum(ev.discarded_thermal_trials for ev in stage1_cache.values()) + sum(
        ev.discarded_thermal_trials for ev in confirm_evals
    )

    direct_gain_pct = (
        ((default_ev.median_ms - winner.median_ms) / default_ev.median_ms) * 100.0
        if default_ev.median_ms > 0
        else 0.0
    )
    direct_speedup = default_ev.median_ms / winner.median_ms if winner.median_ms > 0 else 1.0

    return {
        "algorithm": "factorized_layout_anchor_coordinate_search_with_topk_confirmation",
        "thermal_gating_disclosure": THERMAL_DISCLOSURE,
        "unique_configs_evaluated": len(stage1_cache),
        "total_grid_configs": len(cfg_list),
        "eval_fraction": len(stage1_cache) / float(len(cfg_list)),
        "search_eval_speedup": len(cfg_list) / float(len(stage1_cache)),
        "elapsed_seconds": elapsed_s,
        "default_config": default_config.to_dict(),
        "default_label": default_config.label(),
        "default_eval": default_ev.to_dict(),
        "best_config": winner.config.to_dict(),
        "best_label": winner.config.label(),
        "best_eval": winner.to_dict(),
        "direct_gain_over_default_pct": direct_gain_pct,
        "direct_speedup_over_default": direct_speedup,
        "max_observed_thermal_state": max_thermal_state(all_th) if all_th else "nominal",
        "discarded_thermal_trials": total_disc,
        "memory_before": _snapshot_to_dict(mem_before),
        "memory_after": _snapshot_to_dict(mem_after),
        "swap_delta_mb": swap_delta_mb,
        "swap_growth_flagged": swap_flagged,
        "heavy_processes": heavy_procs,
        "stage1_trace": eval_trace,
        "stage2_confirmation": [ev.to_dict() for ev in confirm_evals],
    }


def evaluate_gemm_exhaustive_grid(
    eval_fn: Callable[[GemmTuneConfig, int, int, int], GemmConfigEval],
    configs: Sequence[GemmTuneConfig],
    *,
    default_config: GemmTuneConfig = DEFAULT_GEMM_TUNE_CONFIG,
    warmup_iters: int = 1,
    trials: int = 5,
    inner_iters: int = 3,
    shuffle_seed: int = 42,
    batch_eval_fn: Callable[[Sequence[GemmTuneConfig], int, int, int], list[GemmConfigEval]] | None = None,
    memory_probe_fn: Callable[[], MemorySnapshot] | None = None,
    heavy_processes_fn: Callable[[], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Exhaustively benchmark every valid GemmTuneConfig in the search space."""
    cfg_list = list(configs)
    rng = random.Random(shuffle_seed)
    shuffled = list(cfg_list)
    rng.shuffle(shuffled)

    mem_probe = memory_probe_fn or probe_memory
    heavy_probe = heavy_processes_fn or snapshot_heavy_processes
    mem_before = mem_probe()
    heavy_procs = heavy_probe()
    t_start = time.perf_counter()

    if batch_eval_fn is not None:
        evals = batch_eval_fn(shuffled, warmup_iters, trials, inner_iters)
    else:
        evals = [eval_fn(cfg, warmup_iters, trials, inner_iters) for cfg in shuffled]

    elapsed_s = time.perf_counter() - t_start
    mem_after = mem_probe()
    swap_delta_mb = mem_after.swap_used_mb - mem_before.swap_used_mb
    swap_flagged = swap_grew(mem_before, mem_after, threshold_mb=DEFAULT_SWAP_GROWTH_THRESHOLD_MB)

    valid = [ev for ev in evals if ev.correctness_passed and math.isfinite(ev.median_ms)]
    if not valid:
        raise RuntimeError("Exhaustive GEMM grid found zero valid configurations")
    ranked = sorted(valid, key=lambda ev: ev.median_ms)
    opt = ranked[0]
    worst = ranked[-1]
    def_ev = next(ev for ev in evals if ev.config == default_config)

    all_th = [ev.thermal_state for ev in evals]
    total_disc = sum(ev.discarded_thermal_trials for ev in evals)

    return {
        "thermal_gating_disclosure": THERMAL_DISCLOSURE,
        "shuffle_seed": shuffle_seed,
        "total_configs": len(cfg_list),
        "valid_configs": len(valid),
        "elapsed_seconds": elapsed_s,
        "grid_optimum_config": opt.config.to_dict(),
        "grid_optimum_label": opt.config.label(),
        "grid_optimum_eval": opt.to_dict(),
        "grid_worst_config": worst.config.to_dict(),
        "grid_worst_eval": worst.to_dict(),
        "grid_default_eval": def_ev.to_dict(),
        "max_observed_thermal_state": max_thermal_state(all_th) if all_th else "nominal",
        "discarded_thermal_trials": total_disc,
        "memory_before": _snapshot_to_dict(mem_before),
        "memory_after": _snapshot_to_dict(mem_after),
        "swap_delta_mb": swap_delta_mb,
        "swap_growth_flagged": swap_flagged,
        "heavy_processes": heavy_procs,
        "ranked_results": [ev.to_dict() for ev in ranked],
    }


def compare_gemm_autotuner_vs_grid(
    autotune_report: dict[str, Any],
    grid_report: dict[str, Any],
) -> dict[str, Any]:
    """Compare GEMM autotuner selection against the exhaustive grid on the same grid table."""
    ranked = grid_report["ranked_results"]
    by_label = {r["label"]: (idx + 1, r) for idx, r in enumerate(ranked)}

    best_lbl = autotune_report["best_label"]
    def_lbl = autotune_report["default_label"]
    if best_lbl not in by_label:
        raise ValueError(f"Autotuner winner {best_lbl} missing from exhaustive grid")
    if def_lbl not in by_label:
        raise ValueError(f"Default config {def_lbl} missing from exhaustive grid")

    grid_opt = ranked[0]
    rank_tuned, grid_tuned = by_label[best_lbl]
    rank_default, grid_default = by_label[def_lbl]

    opt_ms = float(grid_opt["median_ms"])
    tuned_ms = float(grid_tuned["median_ms"])
    default_ms = float(grid_default["median_ms"])

    pct_of_grid_optimum = (opt_ms / tuned_ms) * 100.0 if tuned_ms > 0 else 0.0
    gain_over_default_pct = ((default_ms - tuned_ms) / default_ms) * 100.0 if default_ms > 0 else 0.0
    speedup_over_default = default_ms / tuned_ms if tuned_ms > 0 else 1.0
    grid_opt_gain_over_default_pct = (
        ((default_ms - opt_ms) / default_ms) * 100.0 if default_ms > 0 else 0.0
    )

    return {
        "exact_optimum_match": best_lbl == grid_opt["label"],
        "autotuner_label": best_lbl,
        "autotuner_config": autotune_report["best_config"],
        "grid_optimum_label": grid_opt["label"],
        "grid_optimum_config": grid_opt["config"],
        "default_label": def_lbl,
        "default_config": autotune_report["default_config"],
        "grid_rank_of_autotuner": rank_tuned,
        "grid_rank_of_default": rank_default,
        "total_grid_configs": len(ranked),
        "autotuner_unique_evals": int(autotune_report["unique_configs_evaluated"]),
        "eval_fraction_pct": float(autotune_report["eval_fraction"]) * 100.0,
        "grid_optimum_ms": opt_ms,
        "grid_autotuner_ms": tuned_ms,
        "grid_default_ms": default_ms,
        "grid_optimum_tflops": float(grid_opt["tflops"]),
        "grid_autotuner_tflops": float(grid_tuned["tflops"]),
        "grid_default_tflops": float(grid_default["tflops"]),
        "pct_of_grid_optimum": pct_of_grid_optimum,
        "gain_over_default_pct": gain_over_default_pct,
        "speedup_over_default": speedup_over_default,
        "grid_opt_gain_over_default_pct": grid_opt_gain_over_default_pct,
        "formatted": {
            "pct_of_grid_optimum": f"{fmt_trunc(pct_of_grid_optimum, 2)}%",
            "gain_over_default_pct": f"{fmt_trunc(gain_over_default_pct, 2)}%",
            "speedup_over_default": f"{fmt_trunc(speedup_over_default, 4)}x",
        },
    }


__all__ = [
    "GemmConfigEval",
    "GemmConfigEvaluator",
    "M1_PRO_DRAM_PEAK_GB_S",
    "M1_PRO_FP16_PEAK_TFLOPS",
    "autotune_gemm",
    "build_gemm_search_space",
    "compare_gemm_autotuner_vs_grid",
    "evaluate_gemm_exhaustive_grid",
]
