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
| Inner Iters | `1` |
| Max Allowed Thermal State | `nominal` |

## Arms

| Arm | Name | Backend | Kernel ID | Shape | Dtype | Valid Trials |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | `mlx_quantized_matmul_ffn_gate_up_m8192` | `mlx_quantized_matmul` | `mx.quantized_matmul_q4_g64_ffn_gate_up` | `[8192, 12288, 4096]` | `bf16` | `11` |
| Arm B | `kernel_lang_qmm4_ffn_gate_up_m8192` | `kernel_lang_mlx_metal_kernel` | `qmm_4bit_affine:64x64x32_sg2x2_sw4_vw2_pf1_half` | `[8192, 12288, 4096]` | `bf16` | `11` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 289.0656 | 289.1000 | 0.5164 | [288.7530, 289.4470] | 0.0000% | `student_t_95_mean` |
| Arm B | 209.6374 | 209.6102 | 0.1593 | [209.5032, 209.7173] | -27.4775% | `student_t_95_mean` |
| Paired Diff (B - A) | -79.3474 | -79.4897 | 0.5291 | [-79.8452, -79.1343] | -27.4988% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-27.4496%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-27.6218%, -27.3758%]` (half-width `0.1229%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `11` |
| `valid_trials` | `11` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `ffn_gate_up (language_model.model.layers.0.mlp.gate_proj) M=8192, N=12288, K=4096, group_size=64, bits=4, bf16; cfg=64x64x32_sg2x2_sw4_vw2_pf1_half, max_abs_err=0.03125, max_rel_err=5.56946e+08` |
| `criterion` | `kernel-lang 95% CI strictly faster than mx.quantized_matmul (ci_95_pct_high < 0.0)` |
| `strictly_faster` | `True` |
| `clears_10pct_strict_ci` | `True` |
| `paired_pct_diff` | `-27.4988` |
| `ci_95_pct_low` | `-27.6218` |
| `ci_95_pct_high` | `-27.3758` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `25.00%` (`warn`)
- **Memory Pressure After:** `42.00%` (`normal`)
- **Swap Usage Before:** used `9249.44` MB / total `10240.00` MB / free `990.56` MB
- **Swap Usage After:** used `9097.44` MB / total `10240.00` MB / free `1142.56` MB (delta `-152.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `59338` | `2411.75` | `python` |
| `32806` | `180.09` | `Antigravity Helper (Renderer)` |
| `490` | `143.40` | `Google Chrome` |
| `32790` | `137.54` | `language_server` |
| `42064` | `76.10` | `Google Chrome Helper (Aperitif Renderer)` |
| `94881` | `75.51` | `Google Chrome Helper (Aperitif Renderer)` |
| `89908` | `74.65` | `Google Chrome Helper (Aperitif Renderer)` |
| `23008` | `74.37` | `Grok Bot` |
| `35586` | `67.92` | `Google Chrome Helper (Aperitif Renderer)` |
| `41033` | `66.29` | `Google Chrome Helper (Aperitif Renderer)` |
