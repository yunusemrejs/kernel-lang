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
| Arm A | `mlx_matmul_dense_bf16` | `mlx_native` | `dense_gemm_ffn_gate_up` | `[2048, 12288, 4096]` | `bf16` | `11` |
| Arm B | `kl_gemm_64x128x32_sg4x4_sb_sw4_fp32tg` | `kernel_lang_mlx` | `dense_gemm_ffn_gate_up` | `[2048, 12288, 4096]` | `bf16` | `11` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 53.9440 | 54.1005 | 0.6564 | [53.6595, 54.5415] | 0.0000% | `student_t_95_mean` |
| Arm B | 63.4529 | 63.7009 | 0.9931 | [63.0337, 64.3681] | 17.6272% | `student_t_95_mean` |
| Paired Diff (B - A) | 9.7809 | 9.6004 | 0.6541 | [9.1609, 10.0398] | 17.7969% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `18.1316%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[16.9823%, 18.6115%]` (half-width `0.8146%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `11` |
| `valid_trials` | `11` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `DENSE bf16 GEMM ffn_gate_up (2048x4096 @ 4096x12288) vs native MLX mx.matmul (NOT 4-bit quantized). Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `46.00%` (`normal`)
- **Memory Pressure After:** `42.00%` (`normal`)
- **Swap Usage Before:** used `5430.38` MB / total `6144.00` MB / free `713.62` MB
- **Swap Usage After:** used `5430.38` MB / total `6144.00` MB / free `713.62` MB (delta `0.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `30931` | `1525.60` | `python` |
| `4361` | `1441.40` | `Google Chrome Helper (Aperitif Renderer)` |
| `32806` | `579.93` | `Antigravity Helper (Renderer)` |
| `23047` | `496.54` | `Grok Bot Helper (Renderer)` |
| `490` | `386.56` | `Google Chrome` |
| `32790` | `345.65` | `language_server` |
| `670` | `326.34` | `Google Chrome Helper (Aperitif)` |
| `89908` | `315.71` | `Google Chrome Helper (Aperitif Renderer)` |
| `65701` | `215.14` | `Google Chrome Helper (Aperitif)` |
| `18877` | `176.84` | `Google Chrome Helper (Aperitif Renderer)` |
