# Benchmark Report (PASS)

- **Contract Version:** `0.2`
- **Git Commit:** `299f44bedc87d7b382bb83513026dbd76be8bca3`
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
| Warmup Iters | `5` |
| Trials (Target) | `25` |
| Inner Iters | `4` |
| Max Allowed Thermal State | `nominal` |

## Arms

| Arm | Name | Backend | Kernel ID | Shape | Dtype | Valid Trials |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | `mlx_ref_vec_add` | `mlx_native` | `vec_add` | `[16777216]` | `fp32` | `25` |
| Arm B | `kernel_lang_vec_add` | `mlx_metal_kernel` | `vec_add` | `[16777216]` | `fp32` | `25` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 1.0361 | 1.0770 | 0.1617 | [1.0102, 1.1437] | 0.0000% | `student_t_95_mean` |
| Arm B | 0.9783 | 1.0189 | 0.1619 | [0.9521, 1.0858] | -5.5735% | `student_t_95_mean` |
| Paired Diff (B - A) | -0.0646 | -0.0580 | 0.1477 | [-0.1190, 0.0029] | -5.5995% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-6.2415%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-11.4860%, 0.2869%]` (half-width `5.8865%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `25` |
| `valid_trials` | `25` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `kernel-lang M1 ABBA benchmark for vec_add shape=[16777216] dtype=fp32. Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `69.00%` (`normal`)
- **Memory Pressure After:** `65.00%` (`normal`)
- **Swap Usage Before:** used `5539.94` MB / total `7168.00` MB / free `1628.06` MB
- **Swap Usage After:** used `5539.94` MB / total `7168.00` MB / free `1628.06` MB (delta `0.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `32790` | `1673.59` | `language_server` |
| `32806` | `679.45` | `Antigravity Helper (Renderer)` |
| `34385` | `562.84` | `python` |
| `490` | `272.75` | `Google Chrome` |
| `21313` | `260.53` | `agy` |
| `23047` | `186.48` | `Grok Bot Helper (Renderer)` |
| `89908` | `149.23` | `Google Chrome Helper (Aperitif Renderer)` |
| `23008` | `133.93` | `Grok Bot` |
| `88392` | `129.95` | `Google Chrome Helper (Aperitif Renderer)` |
| `94881` | `90.79` | `Google Chrome Helper (Aperitif Renderer)` |
