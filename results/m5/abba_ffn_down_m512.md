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
| Arm A | `mlx_quantized_matmul_ffn_down_m512` | `mlx_quantized_matmul` | `mx.quantized_matmul_q4_g64_ffn_down` | `[512, 4096, 12288]` | `bf16` | `15` |
| Arm B | `kernel_lang_qmm4_ffn_down_m512` | `kernel_lang_mlx_metal_kernel` | `qmm_4bit_affine:64x64x32_sg2x2_sw4_vw2_pf1_half` | `[512, 4096, 12288]` | `bf16` | `15` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 18.5775 | 18.5788 | 0.0608 | [18.5452, 18.6125] | 0.0000% | `student_t_95_mean` |
| Arm B | 13.6058 | 13.6311 | 0.1026 | [13.5742, 13.6880] | -26.7621% | `student_t_95_mean` |
| Paired Diff (B - A) | -4.9816 | -4.9477 | 0.1132 | [-5.0104, -4.8849] | -26.6327% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-26.8155%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-26.9704%, -26.2950%]` (half-width `0.3377%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `15` |
| `valid_trials` | `15` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `ffn_down (language_model.model.layers.0.mlp.down_proj) M=512, N=4096, K=12288, group_size=64, bits=4, bf16; cfg=64x64x32_sg2x2_sw4_vw2_pf1_half, max_abs_err=0.0625, max_rel_err=3086.06` |
| `criterion` | `kernel-lang 95% CI strictly faster than mx.quantized_matmul (ci_95_pct_high < 0.0)` |
| `strictly_faster` | `True` |
| `clears_10pct_strict_ci` | `True` |
| `paired_pct_diff` | `-26.6327` |
| `ci_95_pct_low` | `-26.9704` |
| `ci_95_pct_high` | `-26.2950` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `30.00%` (`normal`)
- **Memory Pressure After:** `29.00%` (`warn`)
- **Swap Usage Before:** used `8989.56` MB / total `10240.00` MB / free `1250.44` MB
- **Swap Usage After:** used `8973.56` MB / total `10240.00` MB / free `1266.44` MB (delta `-16.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `59338` | `3105.60` | `python` |
| `32790` | `1018.10` | `language_server` |
| `32806` | `537.64` | `Antigravity Helper (Renderer)` |
| `490` | `95.98` | `Google Chrome` |
| `89908` | `80.06` | `Google Chrome Helper (Aperitif Renderer)` |
| `94881` | `55.15` | `Google Chrome Helper (Aperitif Renderer)` |
| `60025` | `52.43` | `Google Chrome Helper (Aperitif Renderer)` |
| `59892` | `52.06` | `Google Chrome Helper (Aperitif Renderer)` |
| `42064` | `51.62` | `Google Chrome Helper (Aperitif Renderer)` |
| `42749` | `47.87` | `Google Chrome Helper (Aperitif Renderer)` |
