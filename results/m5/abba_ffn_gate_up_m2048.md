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
| Arm A | `mlx_quantized_matmul_ffn_gate_up_m2048` | `mlx_quantized_matmul` | `mx.quantized_matmul_q4_g64_ffn_gate_up` | `[2048, 12288, 4096]` | `bf16` | `11` |
| Arm B | `kernel_lang_qmm4_ffn_gate_up_m2048` | `kernel_lang_mlx_metal_kernel` | `qmm_4bit_affine:64x64x32_sg2x2_sw4_vw2_pf1_half` | `[2048, 12288, 4096]` | `bf16` | `11` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 72.5979 | 72.7206 | 0.4181 | [72.4396, 73.0015] | 0.0000% | `student_t_95_mean` |
| Arm B | 52.7666 | 52.7675 | 0.0674 | [52.7222, 52.8128] | -27.3166% | `student_t_95_mean` |
| Paired Diff (B - A) | -19.8388 | -19.9530 | 0.4055 | [-20.2255, -19.6805] | -27.4842% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-27.3270%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-27.8596%, -27.1089%]` (half-width `0.3753%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `11` |
| `valid_trials` | `11` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `ffn_gate_up (language_model.model.layers.0.mlp.gate_proj) M=2048, N=12288, K=4096, group_size=64, bits=4, bf16; cfg=64x64x32_sg2x2_sw4_vw2_pf1_half, max_abs_err=0.03125, max_rel_err=98985.7` |
| `criterion` | `kernel-lang 95% CI strictly faster than mx.quantized_matmul (ci_95_pct_high < 0.0)` |
| `strictly_faster` | `True` |
| `clears_10pct_strict_ci` | `True` |
| `paired_pct_diff` | `-27.4842` |
| `ci_95_pct_low` | `-27.8596` |
| `ci_95_pct_high` | `-27.1089` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `44.00%` (`normal`)
- **Memory Pressure After:** `44.00%` (`normal`)
- **Swap Usage Before:** used `6468.69` MB / total `7168.00` MB / free `699.31` MB
- **Swap Usage After:** used `6468.69` MB / total `7168.00` MB / free `699.31` MB (delta `0.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `59338` | `2216.62` | `python` |
| `32790` | `890.92` | `language_server` |
| `32806` | `559.53` | `Antigravity Helper (Renderer)` |
| `490` | `228.45` | `Google Chrome` |
| `47737` | `214.78` | `agy` |
| `94881` | `129.35` | `Google Chrome Helper (Aperitif Renderer)` |
| `89908` | `113.54` | `Google Chrome Helper (Aperitif Renderer)` |
| `54473` | `111.20` | `mediaanalysisd` |
| `23008` | `103.90` | `Grok Bot` |
| `23047` | `92.03` | `Grok Bot Helper (Renderer)` |
