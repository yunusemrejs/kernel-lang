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
| Arm A | `mlx_quantized_matmul_ffn_down_m8192` | `mlx_quantized_matmul` | `mx.quantized_matmul_q4_g64_ffn_down` | `[8192, 4096, 12288]` | `bf16` | `11` |
| Arm B | `kernel_lang_qmm4_ffn_down_m8192` | `kernel_lang_mlx_metal_kernel` | `qmm_4bit_affine:64x64x32_sg2x2_sw4_vw2_pf1_half` | `[8192, 4096, 12288]` | `bf16` | `11` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 289.6372 | 289.6060 | 0.2516 | [289.4369, 289.7751] | 0.0000% | `student_t_95_mean` |
| Arm B | 208.7556 | 208.7325 | 0.1034 | [208.6630, 208.8019] | -27.9251% | `student_t_95_mean` |
| Paired Diff (B - A) | -80.8833 | -80.8735 | 0.1941 | [-81.0039, -80.7431] | -27.9223% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-27.9257%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-27.9673%, -27.8773%]` (half-width `0.0450%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `11` |
| `valid_trials` | `11` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `ffn_down (language_model.model.layers.0.mlp.down_proj) M=8192, N=4096, K=12288, group_size=64, bits=4, bf16; cfg=64x64x32_sg2x2_sw4_vw2_pf1_half, max_abs_err=0.125, max_rel_err=239615` |
| `criterion` | `kernel-lang 95% CI strictly faster than mx.quantized_matmul (ci_95_pct_high < 0.0)` |
| `strictly_faster` | `True` |
| `clears_10pct_strict_ci` | `True` |
| `paired_pct_diff` | `-27.9223` |
| `ci_95_pct_low` | `-27.9673` |
| `ci_95_pct_high` | `-27.8773` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `27.00%` (`warn`)
- **Memory Pressure After:** `33.00%` (`normal`)
- **Swap Usage Before:** used `8901.56` MB / total `10240.00` MB / free `1338.44` MB
- **Swap Usage After:** used `8853.56` MB / total `10240.00` MB / free `1386.44` MB (delta `-48.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `59338` | `3979.64` | `python` |
| `32790` | `249.40` | `language_server` |
| `490` | `143.28` | `Google Chrome` |
| `32806` | `140.81` | `Antigravity Helper (Renderer)` |
| `60741` | `78.42` | `Google Chrome Helper (Aperitif Renderer)` |
| `60744` | `69.20` | `Google Chrome Helper (Aperitif Renderer)` |
| `94881` | `68.46` | `Google Chrome Helper (Aperitif Renderer)` |
| `41033` | `67.48` | `Google Chrome Helper (Aperitif Renderer)` |
| `42064` | `67.17` | `Google Chrome Helper (Aperitif Renderer)` |
| `60743` | `63.96` | `Google Chrome Helper (Aperitif Renderer)` |
