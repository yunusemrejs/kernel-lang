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
| Arm A | `mlx_matmul_dense_fp16` | `mlx_native` | `dense_gemm_ffn_gate_up` | `[1, 12288, 4096]` | `fp16` | `25` |
| Arm B | `kl_gemm_128x64x32_sg4x2_sb_sw4_fp32tg` | `kernel_lang_mlx` | `dense_gemm_ffn_gate_up` | `[1, 12288, 4096]` | `fp16` | `25` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 0.6714 | 0.6703 | 0.0250 | [0.6600, 0.6806] | 0.0000% | `student_t_95_mean` |
| Arm B | 0.6565 | 0.6601 | 0.0232 | [0.6505, 0.6697] | -2.2098% | `student_t_95_mean` |
| Paired Diff (B - A) | -0.0093 | -0.0102 | 0.0245 | [-0.0203, -0.0001] | -1.5239% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-1.3985%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-3.0324%, -0.0154%]` (half-width `1.5084%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `25` |
| `valid_trials` | `25` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `DENSE fp16 GEMM ffn_gate_up (1x4096 @ 4096x12288) vs native MLX mx.matmul (NOT 4-bit quantized). Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `53.00%` (`normal`)
- **Memory Pressure After:** `53.00%` (`normal`)
- **Swap Usage Before:** used `5430.38` MB / total `6144.00` MB / free `713.62` MB
- **Swap Usage After:** used `5430.38` MB / total `6144.00` MB / free `713.62` MB (delta `0.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `4361` | `1725.04` | `Google Chrome Helper (Aperitif Renderer)` |
| `30931` | `1374.03` | `python` |
| `32806` | `567.51` | `Antigravity Helper (Renderer)` |
| `23047` | `493.71` | `Grok Bot Helper (Renderer)` |
| `490` | `445.89` | `Google Chrome` |
| `32790` | `374.37` | `language_server` |
| `18877` | `348.81` | `Google Chrome Helper (Aperitif Renderer)` |
| `670` | `270.15` | `Google Chrome Helper (Aperitif)` |
| `65701` | `247.87` | `Google Chrome Helper (Aperitif)` |
| `5407` | `234.73` | `agy` |
