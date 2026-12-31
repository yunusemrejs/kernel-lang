# Benchmark Report (PASS)

- **Contract Version:** `0.2`
- **Git Commit:** `adb0bd7ee788949aca215802afe04158440d5804`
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
| Warmup Iters | `2` |
| Trials (Target) | `11` |
| Inner Iters | `2` |
| Max Allowed Thermal State | `nominal` |

## Arms

| Arm | Name | Backend | Kernel ID | Shape | Dtype | Valid Trials |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | `mlx_matmul_dense_bf16` | `mlx_native` | `dense_gemm_ffn_down` | `[2048, 4096, 12288]` | `bf16` | `11` |
| Arm B | `kl_gemm_64x128x32_sg4x4_sb_sw4_fp32tg` | `kernel_lang_mlx` | `dense_gemm_ffn_down` | `[2048, 4096, 12288]` | `bf16` | `11` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 52.7483 | 53.1249 | 0.8978 | [52.5217, 53.7280] | 0.0000% | `student_t_95_mean` |
| Arm B | 62.1627 | 63.1731 | 1.6763 | [62.0469, 64.2993] | 17.8478% | `student_t_95_mean` |
| Paired Diff (B - A) | 9.2607 | 10.0482 | 1.7504 | [8.8722, 11.2242] | 19.0493% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `17.5564%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[16.8199%, 21.2788%]` (half-width `2.2294%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `11` |
| `valid_trials` | `11` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `DENSE bf16 GEMM ffn_down (2048x12288 @ 12288x4096) vs native MLX mx.matmul (NOT 4-bit quantized). Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `44.00%` (`normal`)
- **Memory Pressure After:** `42.00%` (`normal`)
- **Swap Usage Before:** used `5430.38` MB / total `6144.00` MB / free `713.62` MB
- **Swap Usage After:** used `5430.38` MB / total `6144.00` MB / free `713.62` MB (delta `0.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `4361` | `1570.28` | `Google Chrome Helper (Aperitif Renderer)` |
| `30931` | `1332.07` | `python` |
| `32790` | `845.43` | `language_server` |
| `490` | `436.04` | `Google Chrome` |
| `32806` | `407.73` | `Antigravity Helper (Renderer)` |
| `65701` | `307.26` | `Google Chrome Helper (Aperitif)` |
| `670` | `296.84` | `Google Chrome Helper (Aperitif)` |
| `23047` | `209.78` | `Grok Bot Helper (Renderer)` |
| `3768` | `144.43` | `Google Chrome Helper (Aperitif Renderer)` |
| `18877` | `131.35` | `Google Chrome Helper (Aperitif Renderer)` |
