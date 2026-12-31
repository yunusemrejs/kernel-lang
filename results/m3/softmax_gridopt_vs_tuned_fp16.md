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
| Arm A | `softmax_grid_opt_tg=256, u=8, cache=0` | `mlx_metal_kernel` | `softmax` | `[4096, 4096]` | `fp16` | `25` |
| Arm B | `softmax_tuned_tg=512, u=4, cache=0` | `mlx_metal_kernel` | `softmax` | `[4096, 4096]` | `fp16` | `25` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 0.4026 | 0.4070 | 0.0296 | [0.3948, 0.4192] | 0.0000% | `student_t_95_mean` |
| Arm B | 0.3836 | 0.3826 | 0.0043 | [0.3808, 0.3844] | -4.7077% | `student_t_95_mean` |
| Paired Diff (B - A) | -0.0184 | -0.0244 | 0.0311 | [-0.0372, -0.0115] | -6.0676% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-4.5734%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-9.2587%, -2.8764%]` (half-width `3.1911%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `25` |
| `valid_trials` | `25` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `M3 ABBA Grid Optimum vs Autotuner winner for softmax fp16 [4096, 4096] (exact_match=False). Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).` |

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
| `23091` | `2902.59` | `python` |
| `32790` | `1211.25` | `language_server` |
| `32806` | `584.78` | `Antigravity Helper (Renderer)` |
| `23047` | `396.82` | `Grok Bot Helper (Renderer)` |
| `490` | `368.01` | `Google Chrome` |
| `10122` | `295.28` | `agy` |
| `89908` | `289.14` | `Google Chrome Helper (Aperitif Renderer)` |
| `23008` | `163.04` | `Grok Bot` |
| `94881` | `144.68` | `Google Chrome Helper (Aperitif Renderer)` |
| `25026` | `139.23` | `Google Chrome Helper (Aperitif Renderer)` |
