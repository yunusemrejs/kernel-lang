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
| Arm A | `mlx_quantized_matmul_qkv_m512` | `mlx_quantized_matmul` | `mx.quantized_matmul_q4_g64_qkv` | `[512, 8192, 4096]` | `bf16` | `15` |
| Arm B | `kernel_lang_qmm4_qkv_m512` | `kernel_lang_mlx_metal_kernel` | `qmm_4bit_affine:64x64x32_sg2x2_sw4_vw2_pf1_half` | `[512, 8192, 4096]` | `bf16` | `15` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 12.4690 | 12.4815 | 0.0632 | [12.4465, 12.5165] | 0.0000% | `student_t_95_mean` |
| Arm B | 9.1588 | 9.1592 | 0.0253 | [9.1451, 9.1732] | -26.5476% | `student_t_95_mean` |
| Paired Diff (B - A) | -3.3080 | -3.3223 | 0.0661 | [-3.3589, -3.2856] | -26.6446% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-26.5303%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-26.9384%, -26.3508%]` (half-width `0.2938%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `15` |
| `valid_trials` | `15` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `qkv (language_model.model.layers.3.self_attn.q_proj) M=512, N=8192, K=4096, group_size=64, bits=4, bf16; cfg=64x64x32_sg2x2_sw4_vw2_pf1_half, max_abs_err=0.0625, max_rel_err=9385.67` |
| `criterion` | `kernel-lang 95% CI strictly faster than mx.quantized_matmul (ci_95_pct_high < 0.0)` |
| `strictly_faster` | `True` |
| `clears_10pct_strict_ci` | `True` |
| `paired_pct_diff` | `-26.6446` |
| `ci_95_pct_low` | `-26.9384` |
| `ci_95_pct_high` | `-26.3508` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `42.00%` (`normal`)
- **Memory Pressure After:** `42.00%` (`normal`)
- **Swap Usage Before:** used `9081.44` MB / total `10240.00` MB / free `1158.56` MB
- **Swap Usage After:** used `8961.38` MB / total `10240.00` MB / free `1278.62` MB (delta `-120.0600` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `59338` | `1473.46` | `python` |
| `32790` | `218.09` | `language_server` |
| `490` | `206.29` | `Google Chrome` |
| `32806` | `205.20` | `Antigravity Helper (Renderer)` |
| `23008` | `85.28` | `Grok Bot` |
| `42064` | `76.90` | `Google Chrome Helper (Aperitif Renderer)` |
| `94881` | `75.85` | `Google Chrome Helper (Aperitif Renderer)` |
| `59750` | `73.92` | `Google Chrome Helper (Aperitif Renderer)` |
| `35586` | `68.34` | `Google Chrome Helper (Aperitif Renderer)` |
| `41033` | `67.28` | `Google Chrome Helper (Aperitif Renderer)` |
