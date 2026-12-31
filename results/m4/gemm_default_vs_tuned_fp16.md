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
| Warmup Iters | `3` |
| Trials (Target) | `25` |
| Inner Iters | `3` |
| Max Allowed Thermal State | `nominal` |

## Arms

| Arm | Name | Backend | Kernel ID | Shape | Dtype | Valid Trials |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | `kl_gemm_default(32x32x16_sg2x2_sb_sw1_fp32tg)` | `kernel_lang_mlx` | `dense_gemm_qkv_default_vs_tuned` | `[512, 8192, 4096]` | `fp16` | `25` |
| Arm B | `kl_gemm_tuned(128x64x32_sg4x2_sb_sw4_fp32tg)` | `kernel_lang_mlx` | `dense_gemm_qkv_default_vs_tuned` | `[512, 8192, 4096]` | `fp16` | `25` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 11.1366 | 11.1112 | 0.1826 | [11.0359, 11.1866] | 0.0000% | `student_t_95_mean` |
| Arm B | 8.9665 | 8.9695 | 0.1515 | [8.9069, 9.0320] | -19.4860% | `student_t_95_mean` |
| Paired Diff (B - A) | -2.1577 | -2.1417 | 0.1301 | [-2.1954, -2.0880] | -19.2317% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-19.3753%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-19.7139%, -18.7495%]` (half-width `0.4822%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `25` |
| `valid_trials` | `25` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `DENSE fp16 GEMM default vs autotuned config (25-trial ABBA, qkv M=512, N=8192, K=4096; NOT 4-bit quantized). Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `51.00%` (`normal`)
- **Memory Pressure After:** `51.00%` (`normal`)
- **Swap Usage Before:** used `4993.00` MB / total `6144.00` MB / free `1151.00` MB
- **Swap Usage After:** used `4993.00` MB / total `6144.00` MB / free `1151.00` MB (delta `0.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `25605` | `810.28` | `python` |
| `4361` | `722.40` | `Google Chrome Helper (Aperitif Renderer)` |
| `32790` | `632.73` | `language_server` |
| `32806` | `585.60` | `Antigravity Helper (Renderer)` |
| `23047` | `524.87` | `Grok Bot Helper (Renderer)` |
| `18877` | `511.18` | `Google Chrome Helper (Aperitif Renderer)` |
| `490` | `439.07` | `Google Chrome` |
| `5407` | `292.31` | `agy` |
| `65701` | `257.50` | `Google Chrome Helper (Aperitif)` |
| `670` | `216.35` | `Google Chrome Helper (Aperitif)` |
