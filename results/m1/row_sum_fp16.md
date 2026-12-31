# Benchmark Report (UNVERIFIED — Superseded Baseline)

> **UNVERIFIED / SUPERSEDED:** The `-85.0545%` result in this report (`Arm A` median `0.9960 ms` vs `Arm B` `0.1955 ms`) is **UNVERIFIED** and **superseded by [`row_sum_fp16_native.md`](./row_sum_fp16_native.md)**. Arm A (`mlx_ref_row_sum`) did not execute native `mx.sum(x, axis=-1)`; it routed `fp16` input through a compiled `mx.sum(x.astype(mx.float32), axis=-1).astype(x.dtype)` cast wrapper in `kernels/baselines.py`, which does not fuse in MLX 0.33.0 and materializes a full FP32 intermediate tensor in DRAM. Do not cite this number as a comparison against native MLX `mx.sum`.

- **Contract Version:** `0.2`
- **Git Commit:** `299f44bedc87d7b382bb83513026dbd76be8bca3`
- **Overall Result:** **UNVERIFIED** (originally recorded `PASS` against cast-wrapped reference)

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
| Warmup Iters | `5` |
| Trials (Target) | `25` |
| Inner Iters | `15` |
| Max Allowed Thermal State | `nominal` |

## Arms

| Arm | Name | Backend | Kernel ID | Shape | Dtype | Valid Trials |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | `mlx_ref_row_sum` | `mlx_native` | `row_sum` | `[4096, 4096]` | `fp16` | `25` |
| Arm B | `kernel_lang_row_sum` | `mlx_metal_kernel` | `row_sum` | `[4096, 4096]` | `fp16` | `25` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 0.9960 | 1.0444 | 0.1961 | [0.9634, 1.1253] | 0.0000% | `student_t_95_mean` |
| Arm B | 0.1955 | 0.1972 | 0.0086 | [0.1936, 0.2008] | -80.3711% | `student_t_95_mean` |
| Paired Diff (B - A) | -0.8007 | -0.8471 | 0.1956 | [-0.9279, -0.7664] | -85.0545% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-80.3973%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-93.1626%, -76.9464%]` (half-width `8.1080%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `25` |
| `valid_trials` | `25` |
| `discarded_trials` | `0` |
| `discarded_swap_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `kernel-lang M1 ABBA benchmark for row_sum shape=[4096, 4096] dtype=fp16. Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |

## Memory Pressure, Swap & Heavy Processes

- **Method:** `memory_pressure+sysctl_vm_swapusage`
- **Swap Growth Discard Threshold (MB):** `64.00`
- **Discard on Critical Memory Pressure:** `True`
- **Memory Pressure Before:** `68.00%` (`normal`)
- **Memory Pressure After:** `61.00%` (`normal`)
- **Swap Usage Before:** used `5539.94` MB / total `7168.00` MB / free `1628.06` MB
- **Swap Usage After:** used `5539.94` MB / total `7168.00` MB / free `1628.06` MB (delta `0.0000` MB)
- **Max Observed Trial Swap Delta (Accepted Trials):** `0.00` MB
- **Discarded Swap / Memory Pressure Runs:** `0`

### Top Heavy Processes

| PID | RSS (MB) | Process |
| --- | --- | --- |
| `32790` | `1673.60` | `language_server` |
| `32806` | `677.96` | `Antigravity Helper (Renderer)` |
| `34897` | `283.12` | `python` |
| `490` | `272.65` | `Google Chrome` |
| `21313` | `260.51` | `agy` |
| `23047` | `186.48` | `Grok Bot Helper (Renderer)` |
| `89908` | `149.23` | `Google Chrome Helper (Aperitif Renderer)` |
| `23008` | `133.93` | `Grok Bot` |
| `88392` | `129.96` | `Google Chrome Helper (Aperitif Renderer)` |
| `94881` | `90.79` | `Google Chrome Helper (Aperitif Renderer)` |
