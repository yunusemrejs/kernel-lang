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
| Arm A | `mlx_quantized_matmul_ffn_down_m2048` | `mlx_quantized_matmul` | `mx.quantized_matmul_q4_g64_ffn_down` | `[2048, 4096, 12288]` | `bf16` | `11` |
| Arm B | `kernel_lang_qmm4_ffn_down_m2048` | `kernel_lang_mlx_metal_kernel` | `qmm_4bit_affine:64x64x32_sg2x2_sw4_vw2_pf1_half` | `[2048, 4096, 12288]` | `bf16` | `11` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 72.8327 | 72.8216 | 0.0417 | [72.7936, 72.8497] | 0.0000% | `student_t_95_mean` |
| Arm B | 52.6433 | 52.6557 | 0.0850 | [52.5986, 52.7128] | -27.7202% | `student_t_95_mean` |
| Paired Diff (B - A) | -20.2009 | -20.1659 | 0.0732 | [-20.2151, -20.1167] | -27.6880% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-27.7360%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-27.7555%, -27.6205%]` (half-width `0.0675%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `11` |
| `valid_trials` | `11` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `ffn_down (language_model.model.layers.0.mlp.down_proj) M=2048, N=4096, K=12288, group_size=64, bits=4, bf16; cfg=64x64x32_sg2x2_sw4_vw2_pf1_half, max_abs_err=0.125, max_rel_err=1.33514e+09` |
| `criterion` | `kernel-lang 95% CI strictly faster than mx.quantized_matmul (ci_95_pct_high < 0.0)` |
| `strictly_faster` | `True` |
| `clears_10pct_strict_ci` | `True` |
| `paired_pct_diff` | `-27.6880` |
| `ci_95_pct_low` | `-27.7555` |
| `ci_95_pct_high` | `-27.6205` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `29.00%` (`warn`)
- **Memory Pressure After:** `29.00%` (`warn`)
- **Swap Usage Before:** used `8957.56` MB / total `10240.00` MB / free `1282.44` MB
- **Swap Usage After:** used `8949.56` MB / total `10240.00` MB / free `1290.44` MB (delta `-8.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `59338` | `3011.90` | `python` |
| `32790` | `889.35` | `language_server` |
| `32806` | `535.87` | `Antigravity Helper (Renderer)` |
| `490` | `140.23` | `Google Chrome` |
| `60550` | `116.73` | `Blender` |
| `89908` | `87.76` | `Google Chrome Helper (Aperitif Renderer)` |
| `94881` | `58.79` | `Google Chrome Helper (Aperitif Renderer)` |
| `60518` | `57.56` | `Google Chrome Helper (Aperitif Renderer)` |
| `72163` | `57.51` | `Google Chrome Helper (Aperitif Renderer)` |
| `42064` | `54.89` | `Google Chrome Helper (Aperitif Renderer)` |
