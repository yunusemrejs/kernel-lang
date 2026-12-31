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
| Arm A | `mlx_ref_row_sum` | `mlx_native` | `row_sum` | `[4096, 4096]` | `bf16` | `25` |
| Arm B | `kernel_lang_row_sum` | `mlx_metal_kernel` | `row_sum` | `[4096, 4096]` | `bf16` | `25` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 0.3389 | 0.3467 | 0.0289 | [0.3348, 0.3587] | 0.0000% | `student_t_95_mean` |
| Arm B | 0.1978 | 0.2005 | 0.0104 | [0.1962, 0.2048] | -41.6311% | `student_t_95_mean` |
| Paired Diff (B - A) | -0.1411 | -0.1461 | 0.0310 | [-0.1590, -0.1333] | -43.1244% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-41.6368%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-46.9077%, -39.3410%]` (half-width `3.7833%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `25` |
| `valid_trials` | `25` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `kernel-lang M1 ABBA benchmark for row_sum shape=[4096, 4096] dtype=bf16. Perf Arm A: mlx_native: mx.sum(x, axis=-1) (no cast wrapper). Correctness ref: fp32_accumulated: mx.sum(x.astype(mx.float32), axis=-1).astype(x.dtype) (Contract v0.2 requires fp32 accumulation for fp16/bf16 reductions). Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `65.00%` (`normal`)
- **Memory Pressure After:** `65.00%` (`normal`)
- **Swap Usage Before:** used `5464.75` MB / total `7168.00` MB / free `1703.25` MB
- **Swap Usage After:** used `5464.75` MB / total `7168.00` MB / free `1703.25` MB (delta `0.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `32790` | `1440.35` | `language_server` |
| `32806` | `589.28` | `Antigravity Helper (Renderer)` |
| `52654` | `343.25` | `python` |
| `47693` | `252.12` | `agy` |
| `490` | `221.75` | `Google Chrome` |
| `23047` | `172.75` | `Grok Bot Helper (Renderer)` |
| `89908` | `126.64` | `Google Chrome Helper (Aperitif Renderer)` |
| `23008` | `120.09` | `Grok Bot` |
| `23340` | `100.23` | `Grok Bot Helper (Renderer)` |
| `88392` | `97.10` | `Google Chrome Helper (Aperitif Renderer)` |
