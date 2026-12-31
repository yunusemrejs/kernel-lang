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
| Warmup Iters | `3` |
| Trials (Target) | `15` |
| Inner Iters | `3` |
| Max Allowed Thermal State | `nominal` |

## Arms

| Arm | Name | Backend | Kernel ID | Shape | Dtype | Valid Trials |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | `mlx_quantized_matmul_ffn_gate_up_m512` | `mlx_quantized_matmul` | `mx.quantized_matmul_q4_g64_ffn_gate_up` | `[512, 12288, 4096]` | `bf16` | `15` |
| Arm B | `kernel_lang_qmm4_ffn_gate_up_m512` | `kernel_lang_mlx_metal_kernel` | `qmm_4bit_affine:64x64x32_sg2x2_sw4_vw2_pf1_half` | `[512, 12288, 4096]` | `bf16` | `15` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 18.5323 | 18.5343 | 0.0728 | [18.4940, 18.5747] | 0.0000% | `student_t_95_mean` |
| Arm B | 13.5344 | 13.5435 | 0.0335 | [13.5249, 13.5621] | -26.9684% | `student_t_95_mean` |
| Paired Diff (B - A) | -4.9777 | -4.9908 | 0.0846 | [-5.0377, -4.9439] | -26.9306% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-26.8596%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-27.1836%, -26.6775%]` (half-width `0.2530%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `15` |
| `valid_trials` | `15` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `ffn_gate_up (language_model.model.layers.0.mlp.gate_proj) M=512, N=12288, K=4096, group_size=64, bits=4, bf16; cfg=64x64x32_sg2x2_sw4_vw2_pf1_half, max_abs_err=0.03125, max_rel_err=20758.3` |
| `criterion` | `kernel-lang 95% CI strictly faster than mx.quantized_matmul (ci_95_pct_high < 0.0)` |
| `strictly_faster` | `True` |
| `clears_10pct_strict_ci` | `True` |
| `paired_pct_diff` | `-26.9306` |
| `ci_95_pct_low` | `-27.1836` |
| `ci_95_pct_high` | `-26.6775` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `48.00%` (`normal`)
- **Memory Pressure After:** `49.00%` (`normal`)
- **Swap Usage Before:** used `6476.69` MB / total `7168.00` MB / free `691.31` MB
- **Swap Usage After:** used `6468.69` MB / total `7168.00` MB / free `699.31` MB (delta `-8.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `32790` | `1120.23` | `language_server` |
| `59338` | `602.85` | `python` |
| `32806` | `558.15` | `Antigravity Helper (Renderer)` |
| `47737` | `222.50` | `agy` |
| `490` | `216.62` | `Google Chrome` |
| `94881` | `134.81` | `Google Chrome Helper (Aperitif Renderer)` |
| `89908` | `116.68` | `Google Chrome Helper (Aperitif Renderer)` |
| `54473` | `112.46` | `mediaanalysisd` |
| `23008` | `109.81` | `Grok Bot` |
| `23047` | `93.35` | `Grok Bot Helper (Renderer)` |
