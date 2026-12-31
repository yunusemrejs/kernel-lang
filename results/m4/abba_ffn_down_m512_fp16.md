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
| Arm A | `mlx_matmul_dense_fp16` | `mlx_native` | `dense_gemm_ffn_down` | `[512, 4096, 12288]` | `fp16` | `15` |
| Arm B | `kl_gemm_128x64x32_sg4x2_sb_sw4_fp32tg` | `kernel_lang_mlx` | `dense_gemm_ffn_down` | `[512, 4096, 12288]` | `fp16` | `15` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 11.6112 | 11.6246 | 0.2126 | [11.5068, 11.7423] | 0.0000% | `student_t_95_mean` |
| Arm B | 13.9101 | 13.7982 | 0.4005 | [13.5763, 14.0200] | 19.7990% | `student_t_95_mean` |
| Paired Diff (B - A) | 2.2451 | 2.1735 | 0.3277 | [1.9920, 2.3550] | 18.7196% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `19.3358%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[17.1564%, 20.2827%]` (half-width `1.5631%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `15` |
| `valid_trials` | `15` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `DENSE fp16 GEMM ffn_down (512x12288 @ 12288x4096) vs native MLX mx.matmul (NOT 4-bit quantized). Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `47.00%` (`normal`)
- **Memory Pressure After:** `47.00%` (`normal`)
- **Swap Usage Before:** used `5430.38` MB / total `6144.00` MB / free `713.62` MB
- **Swap Usage After:** used `5430.38` MB / total `6144.00` MB / free `713.62` MB (delta `0.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `4361` | `1678.53` | `Google Chrome Helper (Aperitif Renderer)` |
| `30931` | `1259.73` | `python` |
| `23047` | `501.78` | `Grok Bot Helper (Renderer)` |
| `490` | `421.92` | `Google Chrome` |
| `32806` | `413.21` | `Antigravity Helper (Renderer)` |
| `670` | `323.17` | `Google Chrome Helper (Aperitif)` |
| `32790` | `308.07` | `language_server` |
| `18877` | `306.54` | `Google Chrome Helper (Aperitif Renderer)` |
| `65701` | `238.37` | `Google Chrome Helper (Aperitif)` |
| `5407` | `161.20` | `agy` |
