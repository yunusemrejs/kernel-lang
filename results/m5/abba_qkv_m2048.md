# Benchmark Report (PASS)

- **Contract Version:** `0.2`
- **Git Commit:** `d66e2be99e64cc575beb8d823ec6e29ccd891ef9`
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
| Arm A | `mlx_quantized_matmul_qkv_m2048` | `mlx_quantized_matmul` | `mx.quantized_matmul_q4_g64_qkv` | `[2048, 8192, 4096]` | `bf16` | `11` |
| Arm B | `kernel_lang_qmm4_qkv_m2048` | `kernel_lang_mlx_metal_kernel` | `qmm_4bit_affine:64x64x32_sg2x2_sw4_vw2_pf1_half` | `[2048, 8192, 4096]` | `bf16` | `11` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 48.5265 | 48.5104 | 0.0779 | [48.4581, 48.5628] | 0.0000% | `student_t_95_mean` |
| Arm B | 35.3482 | 35.3546 | 0.0935 | [35.2917, 35.4174] | -27.1569% | `student_t_95_mean` |
| Paired Diff (B - A) | -13.1643 | -13.1558 | 0.0728 | [-13.2047, -13.1068] | -27.1106% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-27.1281%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-27.2114%, -27.0097%]` (half-width `0.1008%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `11` |
| `valid_trials` | `11` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `qkv (language_model.model.layers.3.self_attn.q_proj) M=2048, N=8192, K=4096, group_size=64, bits=4, bf16; cfg=64x64x32_sg2x2_sw4_vw2_pf1_half, max_abs_err=0.0625, max_rel_err=46079` |
| `criterion` | `kernel-lang 95% CI strictly faster than mx.quantized_matmul (ci_95_pct_high < 0.0)` |
| `strictly_faster` | `True` |
| `clears_10pct_strict_ci` | `True` |
| `paired_pct_diff` | `-27.1106` |
| `ci_95_pct_low` | `-27.2114` |
| `ci_95_pct_high` | `-27.0097` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `40.00%` (`normal`)
- **Memory Pressure After:** `41.00%` (`normal`)
- **Swap Usage Before:** used `8953.38` MB / total `10240.00` MB / free `1286.62` MB
- **Swap Usage After:** used `8929.38` MB / total `10240.00` MB / free `1310.62` MB (delta `-24.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `59338` | `2865.92` | `python` |
| `32806` | `523.60` | `Antigravity Helper (Renderer)` |
| `32790` | `292.92` | `language_server` |
| `490` | `231.28` | `Google Chrome` |
| `89908` | `96.81` | `Google Chrome Helper (Aperitif Renderer)` |
| `23008` | `91.53` | `Grok Bot` |
| `42064` | `84.17` | `Google Chrome Helper (Aperitif Renderer)` |
| `94881` | `83.25` | `Google Chrome Helper (Aperitif Renderer)` |
| `72163` | `78.96` | `Google Chrome Helper (Aperitif Renderer)` |
| `35586` | `76.56` | `Google Chrome Helper (Aperitif Renderer)` |
