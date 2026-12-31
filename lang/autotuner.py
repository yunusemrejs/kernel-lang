"""M3 kernel autotuner and exhaustive-grid verifier for Apple Silicon Metal (Contract v0.2)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import statistics
import time
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np

from harness.contract import load_and_validate_contract
from harness.memory import MemorySnapshot, probe_memory
from harness.stats import fmt_trunc
from harness.thermal import (
    THERMAL_DISCLOSURE,
    ThermalReading,
    is_throttled,
    max_thermal_state,
    probe_thermal,
)
from kernels.baselines import check_allclose, ensure_metal_device
from lang.codegen_m3 import DEFAULT_SOFTMAX_TUNE_CONFIG, TuneConfig
from lang.codegen_msl import MlxMetalKernelArtifact

M1_PRO_DRAM_PEAK_GB_S = 200.0


@dataclass(frozen=True)
class TuneSpace:
    """Discrete Apple7 tuning space over (tg_size, unroll, tg_cache_elems)."""

    tg_sizes: tuple[int, ...] = (32, 64, 128, 256, 512, 1024)
    unrolls: tuple[int, ...] = (1, 2, 4, 8)
    tg_cache_options: tuple[int, ...] = (0, 4096)
    default_config: TuneConfig = DEFAULT_SOFTMAX_TUNE_CONFIG

    def validate(self) -> None:
        if not self.tg_sizes or not self.unrolls or not self.tg_cache_options:
            raise ValueError("TuneSpace axes must be non-empty")
        self.default_config.validate()
        for cfg in self.all_configs():
            cfg.validate()
        if self.default_config not in self.all_configs():
            raise ValueError(
                f"default_config {self.default_config} must belong to TuneSpace"
            )

    def all_configs(self) -> list[TuneConfig]:
        return [
            TuneConfig(tg_size=tg, unroll=u, tg_cache_elems=cache)
            for cache in self.tg_cache_options
            for tg in self.tg_sizes
            for u in self.unrolls
        ]

    @property
    def size(self) -> int:
        return len(self.tg_sizes) * len(self.unrolls) * len(self.tg_cache_options)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tg_sizes": list(self.tg_sizes),
            "unrolls": list(self.unrolls),
            "tg_cache_options": list(self.tg_cache_options),
            "default_config": self.default_config.to_dict(),
            "total_configs": self.size,
        }


@dataclass(frozen=True)
class ConfigEval:
    """Single config timing & correctness evaluation record."""

    config: TuneConfig
    median_ms: float
    mean_ms: float
    std_ms: float
    trials_ms: tuple[float, ...]
    gb_s: float
    bfu_pct: float
    correctness_passed: bool
    max_abs_err: float
    thermal_state: str
    discarded_thermal_trials: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "median_ms": self.median_ms,
            "mean_ms": self.mean_ms,
            "std_ms": self.std_ms,
            "trials_ms": list(self.trials_ms),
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


class KernelConfigEvaluator:
    """Compiles, verifies, and benchmarks TuneConfig candidates on Apple Silicon Metal."""

    def __init__(
        self,
        artifact: MlxMetalKernelArtifact,
        inputs: Sequence[mx.array],
        expected_np: np.ndarray,
        *,
        dtype: str,
        m_min_bytes: int,
        scalars: dict[str, Any] | None = None,
        reduction_k: int | None = None,
        max_allowed_thermal_state: str = "nominal",
        max_thermal_retries: int = 5,
        thermal_probe_fn: Callable[[], ThermalReading] | None = None,
    ) -> None:
        ensure_metal_device()
        self.artifact = artifact
        self.inputs = tuple(inputs)
        self.expected_np = expected_np
        self.dtype = dtype
        self.m_min_bytes = int(m_min_bytes)
        self.scalars = dict(scalars or {})
        self.reduction_k = reduction_k
        self.max_allowed_thermal_state = max_allowed_thermal_state
        self.max_thermal_retries = max_thermal_retries
        self.thermal_probe_fn = thermal_probe_fn or probe_thermal
        self.contract = load_and_validate_contract()

        # Cache compiled mlx metal_kernel per (unroll, tg_cache_elems) since tg_size is launch-only
        self._kernel_cache: dict[tuple[int, int], tuple[MlxMetalKernelArtifact, Any]] = {}
        self._verified_configs: dict[TuneConfig, tuple[bool, float]] = {}

    def _get_compiled(self, cfg: TuneConfig) -> tuple[MlxMetalKernelArtifact, Any, dict[str, Any]]:
        cfg.validate()
        key = (cfg.unroll, cfg.tg_cache_elems)
        if key not in self._kernel_cache:
            art = self.artifact.with_tune_config(cfg)
            kern = art.build_mlx_kernel()
            self._kernel_cache[key] = (art, kern)
        base_art, kern = self._kernel_cache[key]
        # Update only launch-time tg_size without recompiling MSL
        launch_art = (
            base_art
            if base_art.tune_config == cfg
            else MlxMetalKernelArtifact(
                name=base_art.name,
                input_names=base_art.input_names,
                output_names=base_art.output_names,
                source=base_art.source,
                header=base_art.header,
                template=base_art.template,
                grid=base_art.grid,
                threadgroup=base_art.threadgroup,
                output_shapes=base_art.output_shapes,
                output_dtypes=base_art.output_dtypes,
                kind=base_art.kind,
                ensure_row_contiguous=base_art.ensure_row_contiguous,
                ir=base_art.ir,
                tune_config=cfg,
            )
        )
        launch = launch_art.resolve_launch(self.inputs, scalars=self.scalars)
        return launch_art, kern, launch

    def verify_correctness(self, cfg: TuneConfig) -> tuple[bool, float]:
        if cfg in self._verified_configs:
            return self._verified_configs[cfg]
        _, kern, launch = self._get_compiled(cfg)
        out = kern(**launch)[0]
        mx.eval(out)
        chk = check_allclose(
            out,
            self.expected_np,
            self.dtype,
            self.contract,
            reduction_k=self.reduction_k,
        )
        result = (bool(chk.passed), float(chk.max_abs_err))
        self._verified_configs[cfg] = result
        return result

    def time_one_trial(
        self,
        cfg: TuneConfig,
        *,
        inner_iters: int = 10,
        warmup_batches: int = 0,
    ) -> tuple[float, str, int]:
        """Run optional batched warmup and measure one thermally-gated trial (ms/iter)."""
        _, kern, launch = self._get_compiled(cfg)
        for _ in range(warmup_batches):
            warm_pending = [kern(**launch)[0] for _ in range(inner_iters)]
            mx.eval(*warm_pending)
            warm_pending.clear()

        discarded = 0
        retries = 0
        observed_states: list[str] = []
        while True:
            before = self.thermal_probe_fn()
            observed_states.append(before.thermal_state)
            if is_throttled(before, self.max_allowed_thermal_state):
                discarded += 1
                retries += 1
                if retries > self.max_thermal_retries:
                    raise RuntimeError(
                        f"All thermal retries exhausted for config {cfg}"
                    )
                time.sleep(0.25)
                continue

            pending: list[mx.array] = []
            t0 = time.perf_counter_ns()
            for _ in range(inner_iters):
                pending.append(kern(**launch)[0])
            mx.eval(*pending)
            t1 = time.perf_counter_ns()
            pending.clear()

            after = self.thermal_probe_fn()
            observed_states.append(after.thermal_state)
            if is_throttled(after, self.max_allowed_thermal_state):
                discarded += 1
                retries += 1
                if retries > self.max_thermal_retries:
                    raise RuntimeError(
                        f"All thermal retries exhausted for config {cfg}"
                    )
                time.sleep(0.25)
                continue

            ms = (t1 - t0) / (inner_iters * 1_000_000.0)
            return ms, max_thermal_state(observed_states), discarded

    def build_eval_record(
        self,
        cfg: TuneConfig,
        samples: Sequence[float],
        observed_states: Sequence[str],
        discarded: int,
        *,
        correctness_passed: bool,
        max_abs_err: float,
    ) -> ConfigEval:
        if not correctness_passed or not samples:
            return ConfigEval(
                config=cfg,
                median_ms=float("inf"),
                mean_ms=float("inf"),
                std_ms=float("inf"),
                trials_ms=(),
                gb_s=0.0,
                bfu_pct=0.0,
                correctness_passed=False,
                max_abs_err=max_abs_err,
                thermal_state=max_thermal_state(observed_states) if observed_states else "nominal",
                discarded_thermal_trials=discarded,
            )
        med = float(statistics.median(samples))
        mean = float(statistics.fmean(samples))
        std = float(statistics.stdev(samples)) if len(samples) >= 2 else 0.0
        gb_s = (self.m_min_bytes / (med * 1e-3)) / 1e9 if med > 0 else 0.0
        bfu_pct = (gb_s / M1_PRO_DRAM_PEAK_GB_S) * 100.0
        return ConfigEval(
            config=cfg,
            median_ms=med,
            mean_ms=mean,
            std_ms=std,
            trials_ms=tuple(samples),
            gb_s=gb_s,
            bfu_pct=bfu_pct,
            correctness_passed=True,
            max_abs_err=max_abs_err,
            thermal_state=max_thermal_state(observed_states) if observed_states else "nominal",
            discarded_thermal_trials=discarded,
        )

    def evaluate(
        self,
        cfg: TuneConfig,
        *,
        warmup_iters: int = 2,
        trials: int = 5,
        inner_iters: int = 10,
    ) -> ConfigEval:
        ok, max_abs = self.verify_correctness(cfg)
        if not ok:
            th = self.thermal_probe_fn()
            return self.build_eval_record(
                cfg, (), [th.thermal_state], 0, correctness_passed=False, max_abs_err=max_abs
            )

        samples: list[float] = []
        observed_states: list[str] = []
        discarded_total = 0
        for t_idx in range(trials):
            ms, th_state, disc = self.time_one_trial(
                cfg,
                inner_iters=inner_iters,
                warmup_batches=warmup_iters if t_idx == 0 else 0,
            )
            samples.append(ms)
            observed_states.append(th_state)
            discarded_total += disc

        return self.build_eval_record(
            cfg,
            samples,
            observed_states,
            discarded_total,
            correctness_passed=True,
            max_abs_err=max_abs,
        )

    def evaluate_interleaved(
        self,
        configs: Sequence[TuneConfig],
        *,
        warmup_iters: int = 2,
        trials: int = 7,
        inner_iters: int = 10,
        shuffle_seed: int = 42,
    ) -> list[ConfigEval]:
        """Evaluate configs across temporally interleaved rounds to eliminate burst/drift bias."""
        rng = random.Random(shuffle_seed)
        valid_cfgs: list[TuneConfig] = []
        corr_map: dict[TuneConfig, tuple[bool, float]] = {}
        samples_map: dict[TuneConfig, list[float]] = {c: [] for c in configs}
        states_map: dict[TuneConfig, list[str]] = {c: [] for c in configs}
        disc_map: dict[TuneConfig, int] = {c: 0 for c in configs}

        # Pre-compile, verify correctness, and warm up each config once
        for cfg in configs:
            ok, max_abs = self.verify_correctness(cfg)
            corr_map[cfg] = (ok, max_abs)
            if ok:
                valid_cfgs.append(cfg)
                _, kern, launch = self._get_compiled(cfg)
                for _ in range(warmup_iters):
                    warm_pending = [kern(**launch)[0] for _ in range(inner_iters)]
                    mx.eval(*warm_pending)
                    warm_pending.clear()
            else:
                states_map[cfg].append(self.thermal_probe_fn().thermal_state)

        # Interleaved rounds: each round visits every valid config once in fresh shuffled order
        for _round in range(trials):
            order = list(valid_cfgs)
            rng.shuffle(order)
            for cfg in order:
                ms, th_state, disc = self.time_one_trial(
                    cfg,
                    inner_iters=inner_iters,
                    warmup_batches=1,
                )
                samples_map[cfg].append(ms)
                states_map[cfg].append(th_state)
                disc_map[cfg] += disc

        return [
            self.build_eval_record(
                cfg,
                samples_map[cfg],
                states_map[cfg],
                disc_map[cfg],
                correctness_passed=corr_map[cfg][0],
                max_abs_err=corr_map[cfg][1],
            )
            for cfg in configs
        ]


def _coarse_indices(n: int) -> list[int]:
    """Select strided probe indices covering an axis so every unprobed index is adjacent to a probe."""
    if n <= 3:
        return list(range(n))
    idxs = list(range(1, n, 2))
    if idxs[-1] != n - 1 and (n - 1) - idxs[-1] > 1:
        idxs.append(n - 1)
    return idxs


def _make_config_key(cfg: TuneConfig) -> str:
    return f"tg={cfg.tg_size},u={cfg.unroll},cache={cfg.tg_cache_elems}"


def autotune_kernel(
    eval_fn: Callable[[TuneConfig, int, int, int], ConfigEval],
    space: TuneSpace | None = None,
    *,
    stage1_warmup: int = 3,
    stage1_trials: int = 5,
    stage1_inner_iters: int = 12,
    confirm_top_k: int = 4,
    confirm_warmup: int = 2,
    confirm_trials: int = 7,
    confirm_inner_iters: int = 10,
    batch_eval_fn: Callable[[Sequence[TuneConfig], int, int, int], list[ConfigEval]] | None = None,
    memory_probe_fn: Callable[[], MemorySnapshot] | None = None,
) -> dict[str, Any]:
    """Two-stage Multi-Basin Bracketed Coordinate Search + Top-K Confirmation Racing.

    Evaluates strictly fewer configurations than the exhaustive grid while escaping
    non-separable threadgroup-cache basins (`tg_cache_elems=0` vs `>0`).
    """
    sp = space or TuneSpace()
    sp.validate()
    mem_probe = memory_probe_fn or probe_memory

    mem_before = mem_probe()
    t_start = time.perf_counter()

    stage1_cache: dict[TuneConfig, ConfigEval] = {}
    eval_order: list[dict[str, Any]] = []

    def _probe(cfg: TuneConfig, phase: str) -> ConfigEval:
        if cfg in stage1_cache:
            return stage1_cache[cfg]
        ev = eval_fn(cfg, stage1_warmup, stage1_trials, stage1_inner_iters)
        stage1_cache[cfg] = ev
        entry = ev.to_dict()
        entry["phase"] = phase
        eval_order.append(entry)
        return ev

    # 1. Always evaluate default baseline first
    default_eval = _probe(sp.default_config, "default")

    base_unroll = sp.default_config.unroll
    tg_list = list(sp.tg_sizes)
    unroll_list = list(sp.unrolls)
    coarse_tg_idxs = _coarse_indices(len(tg_list))

    # 2. Multi-basin bracketed coordinate search across each discrete tg_cache mode
    for cache_val in sp.tg_cache_options:
        # 2a. Coarse tg_size bracket at base_unroll
        coarse_evals = [
            (idx, _probe(TuneConfig(tg_size=tg_list[idx], unroll=base_unroll, tg_cache_elems=cache_val), f"coarse_tg_cache{cache_val}"))
            for idx in coarse_tg_idxs
        ]
        best_idx = min(coarse_evals, key=lambda pair: pair[1].median_ms)[0]

        # 2b. Refine immediate tg_size neighbors around coarse winner
        candidate_idxs = [best_idx]
        if best_idx - 1 >= 0:
            candidate_idxs.append(best_idx - 1)
        if best_idx + 1 < len(tg_list):
            candidate_idxs.append(best_idx + 1)

        tg_refined = [
            (idx, _probe(TuneConfig(tg_size=tg_list[idx], unroll=base_unroll, tg_cache_elems=cache_val), f"refine_tg_cache{cache_val}"))
            for idx in candidate_idxs
        ]
        best_tg_idx = min(tg_refined, key=lambda pair: pair[1].median_ms)[0]
        best_tg = tg_list[best_tg_idx]

        # 2c. Sweep unroll factor at winning tg_size
        unroll_evals = [
            (u, _probe(TuneConfig(tg_size=best_tg, unroll=u, tg_cache_elems=cache_val), f"sweep_unroll_cache{cache_val}"))
            for u in unroll_list
        ]
        best_u = min(unroll_evals, key=lambda pair: pair[1].median_ms)[0]

        # 2d. Local tg_size neighbor polish at winning unroll (captures tg_size x unroll coupling)
        for delta in (-1, 1):
            nidx = best_tg_idx + delta
            if 0 <= nidx < len(tg_list):
                _probe(
                    TuneConfig(tg_size=tg_list[nidx], unroll=best_u, tg_cache_elems=cache_val),
                    f"polish_tg_cache{cache_val}",
                )

    valid_stage1 = [ev for ev in stage1_cache.values() if ev.correctness_passed and math.isfinite(ev.median_ms)]
    if not valid_stage1:
        raise RuntimeError("Autotuner found zero correct configurations in search space")

    valid_stage1.sort(key=lambda ev: ev.median_ms)
    top_k = valid_stage1[: max(1, min(confirm_top_k, len(valid_stage1)))]

    # 3. Stage 2: Confirmation racing on top-K candidates (interleaved when batch_eval_fn supplied)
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
        raise RuntimeError("All top-K confirmation candidates failed correctness")

    winner = min(valid_confirm, key=lambda ev: ev.median_ms)
    elapsed_s = time.perf_counter() - t_start
    mem_after = mem_probe()

    all_th = [ev.thermal_state for ev in stage1_cache.values()] + [ev.thermal_state for ev in confirm_evals]
    total_discarded = sum(ev.discarded_thermal_trials for ev in stage1_cache.values()) + sum(
        ev.discarded_thermal_trials for ev in confirm_evals
    )

    direct_gain_pct = (
        ((default_eval.median_ms - winner.median_ms) / default_eval.median_ms) * 100.0
        if default_eval.median_ms > 0
        else 0.0
    )
    direct_speedup = (
        default_eval.median_ms / winner.median_ms if winner.median_ms > 0 else 1.0
    )

    return {
        "algorithm": "multi_basin_bracketed_coordinate_search_with_topk_confirmation",
        "thermal_gating_disclosure": THERMAL_DISCLOSURE,
        "search_space": sp.to_dict(),
        "unique_configs_evaluated": len(stage1_cache),
        "total_grid_configs": sp.size,
        "eval_fraction": len(stage1_cache) / float(sp.size),
        "search_eval_speedup": sp.size / float(len(stage1_cache)),
        "elapsed_seconds": elapsed_s,
        "default_config": sp.default_config.to_dict(),
        "default_eval": default_eval.to_dict(),
        "best_config": winner.config.to_dict(),
        "best_eval": winner.to_dict(),
        "direct_gain_over_default_pct": direct_gain_pct,
        "direct_speedup_over_default": direct_speedup,
        "max_observed_thermal_state": max_thermal_state(all_th) if all_th else "nominal",
        "discarded_thermal_trials": total_discarded,
        "memory_before": _snapshot_to_dict(mem_before),
        "memory_after": _snapshot_to_dict(mem_after),
        "swap_delta_mb": mem_after.swap_used_mb - mem_before.swap_used_mb,
        "stage1_trace": eval_order,
        "stage2_confirmation": [ev.to_dict() for ev in confirm_evals],
    }


def evaluate_exhaustive_grid(
    eval_fn: Callable[[TuneConfig, int, int, int], ConfigEval],
    space: TuneSpace | None = None,
    *,
    warmup_iters: int = 2,
    trials: int = 7,
    inner_iters: int = 10,
    shuffle_seed: int = 42,
    batch_eval_fn: Callable[[Sequence[TuneConfig], int, int, int], list[ConfigEval]] | None = None,
    memory_probe_fn: Callable[[], MemorySnapshot] | None = None,
) -> dict[str, Any]:
    """Exhaustively benchmark every configuration in TuneSpace (temporally interleaved when batch_eval_fn provided)."""
    sp = space or TuneSpace()
    sp.validate()
    mem_probe = memory_probe_fn or probe_memory

    configs = list(sp.all_configs())
    rng = random.Random(shuffle_seed)
    rng.shuffle(configs)

    mem_before = mem_probe()
    t_start = time.perf_counter()

    if batch_eval_fn is not None:
        evals = batch_eval_fn(configs, warmup_iters, trials, inner_iters)
    else:
        evals = [eval_fn(cfg, warmup_iters, trials, inner_iters) for cfg in configs]

    elapsed_s = time.perf_counter() - t_start
    mem_after = mem_probe()

    valid = [ev for ev in evals if ev.correctness_passed and math.isfinite(ev.median_ms)]
    if not valid:
        raise RuntimeError("Exhaustive grid found zero valid configurations")
    ranked = sorted(valid, key=lambda ev: ev.median_ms)
    optimum = ranked[0]
    worst = ranked[-1]
    default_ev = next(ev for ev in evals if ev.config == sp.default_config)

    all_th = [ev.thermal_state for ev in evals]
    total_discarded = sum(ev.discarded_thermal_trials for ev in evals)

    return {
        "thermal_gating_disclosure": THERMAL_DISCLOSURE,
        "search_space": sp.to_dict(),
        "shuffle_seed": shuffle_seed,
        "total_configs": len(configs),
        "valid_configs": len(valid),
        "elapsed_seconds": elapsed_s,
        "grid_optimum_config": optimum.config.to_dict(),
        "grid_optimum_eval": optimum.to_dict(),
        "grid_worst_config": worst.config.to_dict(),
        "grid_worst_eval": worst.to_dict(),
        "grid_default_eval": default_ev.to_dict(),
        "max_observed_thermal_state": max_thermal_state(all_th) if all_th else "nominal",
        "discarded_thermal_trials": total_discarded,
        "memory_before": _snapshot_to_dict(mem_before),
        "memory_after": _snapshot_to_dict(mem_after),
        "swap_delta_mb": mem_after.swap_used_mb - mem_before.swap_used_mb,
        "ranked_results": [ev.to_dict() for ev in ranked],
    }


def compare_autotuner_vs_grid(
    autotune_report: dict[str, Any],
    grid_report: dict[str, Any],
) -> dict[str, Any]:
    """Compare autotuner selection against the exhaustive grid on the same grid table."""
    ranked = grid_report["ranked_results"]
    by_key = {
        (r["config"]["tg_size"], r["config"]["unroll"], r["config"]["tg_cache_elems"]): (idx + 1, r)
        for idx, r in enumerate(ranked)
    }

    best_cfg = autotune_report["best_config"]
    best_key = (best_cfg["tg_size"], best_cfg["unroll"], best_cfg["tg_cache_elems"])
    default_cfg = autotune_report["default_config"]
    default_key = (default_cfg["tg_size"], default_cfg["unroll"], default_cfg["tg_cache_elems"])

    if best_key not in by_key:
        raise ValueError(f"Autotuner config {best_cfg} missing from exhaustive grid results")
    if default_key not in by_key:
        raise ValueError(f"Default config {default_cfg} missing from exhaustive grid results")

    grid_opt = ranked[0]
    rank_of_tuned, grid_tuned = by_key[best_key]
    rank_of_default, grid_default = by_key[default_key]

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
        "exact_optimum_match": best_cfg == grid_opt["config"],
        "autotuner_config": best_cfg,
        "grid_optimum_config": grid_opt["config"],
        "default_config": default_cfg,
        "grid_rank_of_autotuner": rank_of_tuned,
        "grid_rank_of_default": rank_of_default,
        "total_grid_configs": len(ranked),
        "autotuner_unique_evals": int(autotune_report["unique_configs_evaluated"]),
        "eval_fraction_pct": float(autotune_report["eval_fraction"]) * 100.0,
        "grid_optimum_ms": opt_ms,
        "grid_autotuner_ms": tuned_ms,
        "grid_default_ms": default_ms,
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
    "ConfigEval",
    "KernelConfigEvaluator",
    "TuneSpace",
    "autotune_kernel",
    "compare_autotuner_vs_grid",
    "evaluate_exhaustive_grid",
]
