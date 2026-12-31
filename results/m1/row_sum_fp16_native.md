# Benchmark Report (PASS)

- **Contract Version:** `0.2`
- **Git Commit:** `ef519e6d5dbc53d1f49bca128cb016219d5ababd`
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
| Inner Iters | `15` |
| Max Allowed Thermal State | `nominal` |

## Arms

| Arm | Name | Backend | Kernel ID | Shape | Dtype | Valid Trials |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | `mlx_ref_row_sum` | `mlx_native` | `row_sum` | `[4096, 4096]` | `fp16` | `25` |
| Arm B | `kernel_lang_row_sum` | `mlx_metal_kernel` | `row_sum` | `[4096, 4096]` | `fp16` | `25` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 0.2621 | 0.2721 | 0.0360 | [0.2572, 0.2870] | 0.0000% | `student_t_95_mean` |
| Arm B | 0.1937 | 0.1944 | 0.0038 | [0.1928, 0.1960] | -26.1043% | `student_t_95_mean` |
| Paired Diff (B - A) | -0.0680 | -0.0776 | 0.0361 | [-0.0925, -0.0627] | -29.6272% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-25.9538%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-35.3187%, -23.9357%]` (half-width `5.6915%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `25` |
| `valid_trials` | `25` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `kernel-lang M1 ABBA benchmark for row_sum shape=[4096, 4096] dtype=fp16. Perf Arm A: mlx_native: mx.sum(x, axis=-1) (no cast wrapper). Correctness ref: fp32_accumulated: mx.sum(x.astype(mx.float32), axis=-1).astype(x.dtype) (Contract v0.2 requires fp32 accumulation for fp16/bf16 reductions). Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `64.00%` (`normal`)
- **Memory Pressure After:** `63.00%` (`normal`)
- **Swap Usage Before:** used `5464.75` MB / total `7168.00` MB / free `1703.25` MB
- **Swap Usage After:** used `5464.75` MB / total `7168.00` MB / free `1703.25` MB (delta `0.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `32790` | `1382.18` | `language_server` |
| `32806` | `455.90` | `Antigravity Helper (Renderer)` |
| `52456` | `283.20` | `python` |
| `47693` | `250.65` | `agy` |
| `490` | `219.71` | `Google Chrome` |
| `23047` | `172.75` | `Grok Bot Helper (Renderer)` |
| `89908` | `126.18` | `Google Chrome Helper (Aperitif Renderer)` |
| `23008` | `120.09` | `Grok Bot` |
| `23340` | `100.12` | `Grok Bot Helper (Renderer)` |
| `88392` | `96.85` | `Google Chrome Helper (Aperitif Renderer)` |
