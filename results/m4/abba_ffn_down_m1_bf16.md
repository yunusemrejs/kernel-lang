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
| Warmup Iters | `5` |
| Trials (Target) | `25` |
| Inner Iters | `15` |
| Max Allowed Thermal State | `nominal` |

## Arms

| Arm | Name | Backend | Kernel ID | Shape | Dtype | Valid Trials |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | `mlx_matmul_dense_bf16` | `mlx_native` | `dense_gemm_ffn_down` | `[1, 4096, 12288]` | `bf16` | `25` |
| Arm B | `kl_gemm_64x128x32_sg4x4_sb_sw4_fp32tg` | `kernel_lang_mlx` | `dense_gemm_ffn_down` | `[1, 4096, 12288]` | `bf16` | `25` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 0.3830 | 0.3864 | 0.0414 | [0.3693, 0.4036] | 0.0000% | `student_t_95_mean` |
| Arm B | 0.6023 | 0.6023 | 0.0415 | [0.5851, 0.6195] | 57.2450% | `student_t_95_mean` |
| Paired Diff (B - A) | 0.2108 | 0.2158 | 0.0595 | [0.1912, 0.2404] | 56.3535% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `55.0397%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[49.9331%, 62.7740%]` (half-width `6.4204%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `25` |
| `valid_trials` | `25` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `DENSE bf16 GEMM ffn_down (1x12288 @ 12288x4096) vs native MLX mx.matmul (NOT 4-bit quantized). Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `43.00%` (`normal`)
- **Memory Pressure After:** `43.00%` (`normal`)
- **Swap Usage Before:** used `5430.38` MB / total `6144.00` MB / free `713.62` MB
- **Swap Usage After:** used `5430.38` MB / total `6144.00` MB / free `713.62` MB (delta `0.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `4361` | `1723.54` | `Google Chrome Helper (Aperitif Renderer)` |
| `30931` | `1253.64` | `python` |
| `32806` | `479.59` | `Antigravity Helper (Renderer)` |
| `490` | `411.68` | `Google Chrome` |
| `23047` | `375.81` | `Grok Bot Helper (Renderer)` |
| `65701` | `304.37` | `Google Chrome Helper (Aperitif)` |
| `670` | `300.76` | `Google Chrome Helper (Aperitif)` |
| `89908` | `293.00` | `Google Chrome Helper (Aperitif Renderer)` |
| `32790` | `191.32` | `language_server` |
| `18877` | `146.84` | `Google Chrome Helper (Aperitif Renderer)` |
