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
| Arm A | `mlx_quantized_matmul_qkv_m8192` | `mlx_quantized_matmul` | `mx.quantized_matmul_q4_g64_qkv` | `[8192, 8192, 4096]` | `bf16` | `11` |
| Arm B | `kernel_lang_qmm4_qkv_m8192` | `kernel_lang_mlx_metal_kernel` | `qmm_4bit_affine:64x64x32_sg2x2_sw4_vw2_pf1_half` | `[8192, 8192, 4096]` | `bf16` | `11` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 192.7834 | 192.8299 | 0.4362 | [192.5368, 193.1230] | 0.0000% | `student_t_95_mean` |
| Arm B | 139.9805 | 139.9247 | 0.1156 | [139.8469, 140.0024] | -27.3897% | `student_t_95_mean` |
| Paired Diff (B - A) | -52.8003 | -52.9052 | 0.3886 | [-53.1663, -52.6441] | -27.4428% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-27.3884%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-27.5782%, -27.3073%]` (half-width `0.1354%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `11` |
| `valid_trials` | `11` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `qkv (language_model.model.layers.3.self_attn.q_proj) M=8192, N=8192, K=4096, group_size=64, bits=4, bf16; cfg=64x64x32_sg2x2_sw4_vw2_pf1_half, max_abs_err=0.0625, max_rel_err=103084` |
| `criterion` | `kernel-lang 95% CI strictly faster than mx.quantized_matmul (ci_95_pct_high < 0.0)` |
| `strictly_faster` | `True` |
| `clears_10pct_strict_ci` | `True` |
| `paired_pct_diff` | `-27.4428` |
| `ci_95_pct_low` | `-27.5782` |
| `ci_95_pct_high` | `-27.3073` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `26.00%` (`warn`)
- **Memory Pressure After:** `37.00%` (`normal`)
- **Swap Usage Before:** used `9341.56` MB / total `10240.00` MB / free `898.44` MB
- **Swap Usage After:** used `9269.56` MB / total `10240.00` MB / free `970.44` MB (delta `-72.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `59338` | `3637.28` | `python` |
| `490` | `133.84` | `Google Chrome` |
| `32806` | `95.79` | `Antigravity Helper (Renderer)` |
| `60025` | `66.34` | `Google Chrome Helper (Aperitif Renderer)` |
| `94881` | `58.46` | `Google Chrome Helper (Aperitif Renderer)` |
| `59750` | `56.03` | `Google Chrome Helper (Aperitif Renderer)` |
| `42064` | `55.85` | `Google Chrome Helper (Aperitif Renderer)` |
| `59651` | `55.15` | `Google Chrome Helper (Aperitif Renderer)` |
| `59892` | `54.51` | `Google Chrome Helper (Aperitif Renderer)` |
| `35586` | `50.96` | `Google Chrome Helper (Aperitif Renderer)` |
