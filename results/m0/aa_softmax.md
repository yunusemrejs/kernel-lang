# Benchmark Report (PASS)

- **Contract Version:** `0.1`
- **Git Commit:** `2bf88442a4f9d53d87d90cb72415010405544006`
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
| Warmup Iters | `15` |
| Trials (Target) | `30` |
| Inner Iters | `200` |
| Max Allowed Thermal State | `nominal` |

## Arms

| Arm | Name | Backend | Kernel ID | Shape | Dtype | Valid Trials |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | `mlx_softmax_last_axis_arm_a` | `mlx_metal` | `softmax_last_axis` | `[1024, 4096]` | `fp32` | `30` |
| Arm B | `mlx_softmax_last_axis_arm_b` | `mlx_metal` | `softmax_last_axis` | `[1024, 4096]` | `fp32` | `30` |

## Statistical Summary (Truncated Toward Zero, 4 Decimals)

| Series | Median (ms) | Mean (ms) | Stddev (ms) | 95% CI (ms) | Pct Diff | CI Method |
| --- | --- | --- | --- | --- | --- | --- |
| Arm A | 0.2097 | 0.2099 | 0.0054 | [0.2079, 0.2120] | 0.0000% | `student_t_95_mean` |
| Arm B | 0.2071 | 0.2087 | 0.0061 | [0.2064, 0.2110] | -1.2662% | `student_t_95_mean` |
| Paired Diff (B - A) | -0.0017 | -0.0012 | 0.0078 | [-0.0041, 0.0016] | -0.5936% | `student_t_95_mean` |

- **Paired Diff Median (% vs Arm A Median):** `-0.8358%`
- **Paired Diff Mean 95% CI (% vs Arm A Median):** `[-1.9970%, 0.8096%]` (half-width `1.4033%`)

## Pass / Fail Criteria

| Criterion | Value |
| --- | --- |
| `correctness_passed` | `True` |
| `min_valid_trials` | `30` |
| `valid_trials` | `30` |
| `discarded_trials` | `0` |
| `max_allowed_thermal_state` | `nominal` |
| `notes` | `M0 Test (a) A/A softmax (1024, 4096) fp32: pct_diff=-0.5936%, ci_95_pct=[-1.9970%, 0.8096%], half_width_pct=1.4033% <= 2.0%, ci_contains_zero=True.` |
| `ci_contains_zero` | `True` |
| `ci_95_half_width_pct` | `1.4033` |
| `target_pct_diff_threshold` | `2.0000` |

## Discarded Throttled Runs

| Timestamp (UTC) | Trial Index | Arm | Thermal State | Before | After | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| _None (0 discarded throttled runs)_ | - | - | - | - | - | - |
