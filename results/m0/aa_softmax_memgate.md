# Benchmark Report (PASS)

- **Contract Version:** `0.2`
- **Git Commit:** `f322950c483124718f205d80cbbcb7118950d8a7`
- **Overall Result:** **PASS**

## Thermal Gating Disclosure

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

- **Method:** `ProcessInfo.thermalState`
- **Powermetrics Available:** `False`
- **GPU Frequency Gating:** `unavailable_no_sudo`
- **Pre-Run State:** `nominal`
- **Post-Run State:** `nominal`
- **Max Observed State:** `nominal`
- **Discarded Throttled Runs:** `0`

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
| Warmup Iters | `15` |
| Trials (Target) | `30` |
| Inner Iters | `200` |
| Max Allowed Thermal State | `nominal` |

## Arms

| Arm | Name | Backend | Kernel ID | Shape | Dtype | Valid Trials |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | `mlx_softmax_last_axis_arm_a` | `mlx_metal` | `softmax_last_axis` | `[1024, 4096]` | `fp32` | `30` |
| Arm B | `mlx_softmax_last_axis_arm_b` | `mlx_metal` | `softmax_last_axis` | `[1024, 4096]` | `fp32` | `30` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 0.2101 | 0.2107 | 0.0092 | [0.2073, 0.2142] | 0.0000% | `student_t_95_mean` |
| Arm B | 0.2076 | 0.2084 | 0.0060 | [0.2061, 0.2107] | -1.2094% | `student_t_95_mean` |
| Paired Diff (B - A) | -0.0028 | -0.0023 | 0.0069 | [-0.0049, 0.0002] | -1.1122% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-1.3671%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-2.3450%, 0.1205%]` (half-width `1.2328%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `30` |
| `valid_trials` | `30` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `2` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `M0 Checkpoint (a) memory-gated A/A softmax_last_axis (1024x4096 fp32, swap_threshold=64.0MB): pct_diff=-1.1122%, ci_95_pct=[-2.3450%, 0.1205%], half_width_pct=1.2328% <= 2.0% (met=True), ci_contains_zero=True, valid_trials=30.` |
| `ci_contains_zero` | `True` |
| `ci_95_half_width_pct` | `1.2328` |
| `target_pct_diff_threshold` | `2.0000` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `28.00%` (`warn`)
- **Memory Pressure After:** `33.00%` (`normal`)
- **Swap Usage Before:** used `8300.75` MB / total `9216.00` MB / free `915.25` MB
- **Swap Usage After:** used `8485.94` MB / total `10240.00` MB / free `1754.06` MB (delta `185.1900` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `2`

### Discarded Swap / Memory Pressure Runs

| Trial Index | Arm | Swap Before (MB) | Swap After (MB) | Delta (MB) | Mem Pressure Before | Mem Pressure After | Reason | Timestamp (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0` | `abba_trial` | `8300.75` | `8512.62` | `211.8700` | `30.00%` (`normal`) | `25.00%` (`warn`) | `swap_growth_exceeded_threshold` | `2026-12-31T19:04:21.173514Z` |
| `0` | `abba_trial` | `8471.19` | `8773.56` | `302.3699` | `28.00%` (`warn`) | `30.00%` (`normal`) | `swap_growth_exceeded_threshold` | `2026-12-31T19:04:26.971374Z` |

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `38890` | `2130.70` | `python` |
| `23047` | `245.87` | `Grok Bot Helper (Renderer)` |
| `32790` | `186.15` | `language_server` |
| `32806` | `133.26` | `Antigravity Helper (Renderer)` |
| `490` | `88.37` | `Google Chrome` |
| `41796` | `72.98` | `python` |
| `15657` | `69.57` | `agy` |
| `38896` | `60.20` | `chrome-headless-shell` |
| `23008` | `57.85` | `Grok Bot` |
| `55973` | `44.85` | `Grok Bot Helper` |
