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
| Trials (Target) | `15` |
| Inner Iters | `3` |
| Max Allowed Thermal State | `nominal` |

## Arms

| Arm | Name | Backend | Kernel ID | Shape | Dtype | Valid Trials |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | `mlx_matmul_dense_bf16` | `mlx_native` | `dense_gemm_ffn_gate_up` | `[512, 12288, 4096]` | `bf16` | `15` |
| Arm B | `kl_gemm_64x128x32_sg4x4_sb_sw4_fp32tg` | `kernel_lang_mlx` | `dense_gemm_ffn_gate_up` | `[512, 12288, 4096]` | `bf16` | `15` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 13.5519 | 13.5657 | 0.1406 | [13.4878, 13.6435] | 0.0000% | `student_t_95_mean` |
| Arm B | 15.8070 | 15.8393 | 0.1681 | [15.7461, 15.9324] | 16.6403% | `student_t_95_mean` |
| Paired Diff (B - A) | 2.2990 | 2.2736 | 0.2049 | [2.1601, 2.3871] | 16.7770% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `16.9644%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[15.9394%, 17.6147%]` (half-width `0.8376%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `15` |
| `valid_trials` | `15` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `DENSE bf16 GEMM ffn_gate_up (512x4096 @ 4096x12288) vs native MLX mx.matmul (NOT 4-bit quantized). Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `46.00%` (`normal`)
- **Memory Pressure After:** `46.00%` (`normal`)
- **Swap Usage Before:** used `5430.38` MB / total `6144.00` MB / free `713.62` MB
- **Swap Usage After:** used `5430.38` MB / total `6144.00` MB / free `713.62` MB (delta `0.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `30931` | `1525.56` | `python` |
| `4361` | `1425.60` | `Google Chrome Helper (Aperitif Renderer)` |
| `32806` | `548.12` | `Antigravity Helper (Renderer)` |
| `23047` | `494.10` | `Grok Bot Helper (Renderer)` |
| `490` | `381.12` | `Google Chrome` |
| `32790` | `333.50` | `language_server` |
| `670` | `326.18` | `Google Chrome Helper (Aperitif)` |
| `89908` | `314.45` | `Google Chrome Helper (Aperitif Renderer)` |
| `65701` | `214.93` | `Google Chrome Helper (Aperitif)` |
| `18877` | `170.03` | `Google Chrome Helper (Aperitif Renderer)` |
