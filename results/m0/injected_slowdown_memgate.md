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
| Arm A | `mlx_softmax_last_axis_baseline` | `mlx_metal` | `softmax_last_axis` | `[1024, 4096]` | `fp32` | `30` |
| Arm B | `mlx_softmax_last_axis_plus_51_rows` | `mlx_metal` | `softmax_last_axis` | `[1024, 4096]` | `fp32` | `30` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 0.2228 | 0.2203 | 0.0168 | [0.2140, 0.2266] | 0.0000% | `student_t_95_mean` |
| Arm B | 0.2377 | 0.2350 | 0.0192 | [0.2278, 0.2422] | 6.6801% | `student_t_95_mean` |
| Paired Diff (B - A) | 0.0150 | 0.0147 | 0.0118 | [0.0102, 0.0191] | 6.6051% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `6.7323%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[4.6201%, 8.5902%]` (half-width `1.9850%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `30` |
| `valid_trials` | `30` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `2` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `M0 Checkpoint (b) memory-gated injected ~5% slowdown (+51 extra softmax rows on Metal GPU, swap_threshold=64.0MB): measured_pct_diff=6.6051%, ci_95_pct=[4.6201%, 8.5902%], ci_excludes_zero=True, valid_trials=30.` |
| `ci_excludes_zero` | `True` |
| `measured_pct_diff` | `6.6051` |
| `calibrated_k_rows` | `51` |
| `target_pct_diff_threshold` | `5.0000` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `45.00%` (`normal`)
- **Memory Pressure After:** `56.00%` (`normal`)
- **Swap Usage Before:** used `7912.19` MB / total `9216.00` MB / free `1303.81` MB
- **Swap Usage After:** used `9297.62` MB / total `10240.00` MB / free `942.38` MB (delta `1385.4300` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `40.68` MB
- **Discarded Swap / Memory Pressure Runs:** `2`

### Discarded Swap / Memory Pressure Runs

| Trial Index | Arm | Swap Before (MB) | Swap After (MB) | Delta (MB) | Mem Pressure Before | Mem Pressure After | Reason | Timestamp (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `11` | `abba_trial` | `7692.81` | `7859.00` | `166.1899` | `27.00%` (`warn`) | `31.00%` (`normal`) | `swap_growth_exceeded_threshold` | `2026-12-31T19:04:44.500124Z` |
| `27` | `abba_trial` | `8026.38` | `8102.88` | `76.5000` | `27.00%` (`warn`) | `28.00%` (`warn`) | `swap_growth_exceeded_threshold` | `2026-12-31T19:04:54.419211Z` |

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `38890` | `1164.28` | `python` |
| `32806` | `253.26` | `Antigravity Helper (Renderer)` |
| `32790` | `247.31` | `language_server` |
| `23047` | `241.95` | `Grok Bot Helper (Renderer)` |
| `15657` | `182.84` | `agy` |
| `490` | `147.62` | `Google Chrome` |
| `42519` | `89.79` | `Google Chrome Helper (Aperitif Renderer)` |
| `94881` | `84.07` | `Google Chrome Helper (Aperitif Renderer)` |
| `89908` | `83.65` | `Google Chrome Helper (Aperitif Renderer)` |
| `41796` | `75.95` | `python` |
