# Benchmark Report (PASS)

- **Contract Version:** `0.2`
- **Git Commit:** `9ad892281cd540b482698c7c175d376860f85e84`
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
| Warmup Iters | `10` |
| Trials (Target) | `25` |
| Inner Iters | `20` |
| Max Allowed Thermal State | `nominal` |

## Arms

| Arm | Name | Backend | Kernel ID | Shape | Dtype | Valid Trials |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | `mlx_native_softmax` | `mlx_native` | `softmax` | `[2048, 4096]` | `fp32` | `25` |
| Arm B | `kernel_lang_tiled_softmax` | `mlx_metal_kernel` | `softmax` | `[2048, 4096]` | `fp32` | `25` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 0.3917 | 0.3905 | 0.0136 | [0.3848, 0.3961] | 0.0000% | `student_t_95_mean` |
| Arm B | 0.4478 | 0.4478 | 0.0033 | [0.4464, 0.4492] | 14.3170% | `student_t_95_mean` |
| Paired Diff (B - A) | 0.0548 | 0.0573 | 0.0144 | [0.0513, 0.0633] | 14.6437% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `14.0094%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[13.1164%, 16.1710%]` (half-width `1.5273%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `25` |
| `valid_trials` | `25` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `M3 ABBA Native mx.softmax vs explicit tiled/shared-memory tiled_softmax.x fp32 [2048, 4096]. Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `56.00%` (`normal`)
- **Memory Pressure After:** `56.00%` (`normal`)
- **Swap Usage Before:** used `5656.25` MB / total `7168.00` MB / free `1511.75` MB
- **Swap Usage After:** used `5656.25` MB / total `7168.00` MB / free `1511.75` MB (delta `0.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `23091` | `2934.65` | `python` |
| `32790` | `1211.23` | `language_server` |
| `32806` | `584.78` | `Antigravity Helper (Renderer)` |
| `23047` | `396.82` | `Grok Bot Helper (Renderer)` |
| `490` | `368.01` | `Google Chrome` |
| `10122` | `295.28` | `agy` |
| `89908` | `289.14` | `Google Chrome Helper (Aperitif Renderer)` |
| `23008` | `163.04` | `Grok Bot` |
| `94881` | `144.68` | `Google Chrome Helper (Aperitif Renderer)` |
| `25026` | `139.23` | `Google Chrome Helper (Aperitif Renderer)` |
