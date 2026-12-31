# Benchmark Report (PASS)

- **Contract Version:** `0.1`
- **Git Commit:** `2bf88442a4f9d53d87d90cb72415010405544006`
- **Overall Result:** **PASS**

## Thermal Gating Disclosure

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

- **Method:** `ProcessInfo.thermalState`
- **Powermetrics Available:** `False`
- **GPU Frequency Gating:** `unavailable_no_sudo`
- **Pre-Run State:** `fair`
- **Post-Run State:** `fair`
- **Max Observed State:** `fair`
- **Discarded Throttled Runs:** `5`

## Pinned Versions

| Component | Version |
| --- | --- |
| Python | `3.13.13` |
| MLX | `0.33.0` |
| NumPy | `2.6.0` |
| Swift | `Apple Swift version 6.2.3 (swiftlang-6.2.3.3.21 clang-1700.6.3.2)` |
| OS | `macOS 27.3.1` |
| OS Build | `26C91` |

## Machine

| Property | Value |
| --- | --- |
| Model Name | `MacBook Pro` |
| Model Identifier | `MacBookPro18,1` |
| Chip | `Apple M1 Pro` |
| GPU Cores | `16` |
| Apple GPU Family | `7` |
| Memory (GB) | `16` |

## Benchmark Configuration

| Parameter | Value |
| --- | --- |
| Interleaving | `ABBA` |
| Warmup Iters | `1` |
| Trials (Target) | `3` |
| Inner Iters | `10` |
| Max Allowed Thermal State | `nominal` |

## Arms

| Arm | Name | Backend | Kernel ID | Shape | Dtype | Valid Trials |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | `mlx_softmax_last_axis_thermal_arm_a` | `mlx_metal` | `softmax_last_axis` | `[1024, 4096]` | `fp32` | `0` |
| Arm B | `mlx_softmax_last_axis_thermal_arm_b` | `mlx_metal` | `softmax_last_axis` | `[1024, 4096]` | `fp32` | `0` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 0.0000 | 0.0000 | 0.0000 | [0.0000, 0.0000] | 0.0000% | `student_t_95_mean` |
| Arm B | 0.0000 | 0.0000 | 0.0000 | [0.0000, 0.0000] | 0.0000% | `student_t_95_mean` |
| Paired Diff (B - A) | 0.0000 | 0.0000 | 0.0000 | [0.0000, 0.0000] | 0.0000% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `0.0000%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[0.0000%, 0.0000%]` (half-width `0.0000%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `0` |
| `valid_trials` | `0` |
| `discarded_trials` | `5` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `M0 Checkpoint (c) live thermal throttling gate: heatup_seconds=65.5s, max_observed_state=fair, discarded_throttled_runs=5, trajectory=[0.0s:nominal -> 5.0s:nominal -> 10.1s:nominal -> 15.1s:nominal -> 20.2s:nominal -> 25.2s:nominal -> 30.2s:nominal -> 35.2s:nominal -> 40.3s:nominal -> 45.3s:nominal -> 50.4s:nominal -> 55.5s:nominal -> 60.5s:nominal -> 65.5s:fair].` |
| `heatup_seconds` | `65.5300` |
| `discarded_throttled_count` | `5` |
| `max_observed_thermal_state` | `fair` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| `2026-12-31T17:09:36.624333Z` | `0` | `abba_trial` | `fair` | `fair` | `fair` | `pre_trial_throttled` |
| `2026-12-31T17:09:38.182060Z` | `0` | `abba_trial` | `fair` | `fair` | `fair` | `pre_trial_throttled` |
| `2026-12-31T17:09:39.702654Z` | `0` | `abba_trial` | `fair` | `fair` | `fair` | `pre_trial_throttled` |
| `2026-12-31T17:09:41.239722Z` | `0` | `abba_trial` | `fair` | `fair` | `fair` | `pre_trial_throttled` |
| `2026-12-31T17:09:42.766301Z` | `0` | `abba_trial` | `fair` | `fair` | `fair` | `pre_trial_throttled` |
