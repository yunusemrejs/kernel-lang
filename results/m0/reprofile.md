# M0 Step A — Lower-Swap Re-Profile of Qwen3.5-9B (End-to-End Results)

> **Scope:** Lower-swap re-profile of `Qwen3.5-9B` on Apple M1 Pro — **end-to-end results** (`e2e_1k` and `e2e_8k` stages complete); per-op section pending (follow-up commit).
>
> **Verdict (End-to-End Close Pair `llama.cpp Q4_0` / `mlx-lm 4-bit g64`):** **`CONTINUE_M1`** — M1 proceeds: format-matched close-pair prefill gap (llama.cpp Q4_0 / mlx-lm 4-bit g64) is 1.375x at 1k and 1.335x at 8k — both >= 1.15x threshold under low-swap nominal-thermal re-profiling.
>
> **Thermal Gating Disclosure:** Thermal gating: `ProcessInfo.thermalState` only; GPU-frequency gating via powermetrics is unavailable (no sudo).
>
> **Timing Disclosure:** These are each tool's own native timing (`llama-bench` JSON output for `llama.cpp` Metal with `-fa 1`; synchronized Python `mlx-lm` timing with prompt caching OFF for `mlx-lm`), not an external client/HTTP harness.
>
> **Statistics & Truncation Disclosure:** 95% confidence intervals use the exact Student-t method (`harness/stats.py:summarize_series`, same method as M0) over **unflagged runs only**. All reported decimals are truncated toward zero via `harness/stats.py:fmt_trunc` (`ROUND_DOWN`, never rounded up). Raw JSON: `results/m0/reprofile.json`.

---

## Formats

| Runtime / Format | Artifact | BPW (Tensor / Text) | BPW (File / All) | File Size (GB) | File Size (GiB) | Tensor Data (GB) | Logical Params | Δ BPW vs MLX | Within 0.3 BPW? |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `llama.cpp Q4_0` | `Qwen3.5-9B-Q4_0.gguf` | `4.7965` | `4.8063` | `5.3794` | `5.0099` | `5.3684` | `8,953,803,264` | `+0.2951` | **YES** |
| `llama.cpp Q4_K_M` | `Qwen3.5-9B-Q4_K_M.gguf` | `5.0656` | `5.0754` | `5.6805` | `5.2903` | `5.6695` | `8,953,803,264` | `+0.5642` | **NO** |
| `MLX 4-bit g64` | `Qwen3.5-9B-MLX-4bit` (`4-bit affine g=64`) | `4.5014` *(text)* | `5.0587` *(all)* | `5.9502` *(all)* / `5.0380` *(text)* | `5.5416` *(all)* | `5.0380` *(text)* | `8,953,803,264` *(text)* | `0.0000` | baseline |

---

## End-to-End Throughput (Unflagged Runs Only)

All summary tables below exclude flagged runs (see **Swap Gating & Excluded Runs**). Each row lists `n` (unflagged sample count), `median`, sample `stddev` (`ddof=1`), exact Student-t `95% CI` (same method as M0), alongside `bpw` and file size.

### Prefill 1k (`pp1024`)

| Runtime | n (unflagged) | Median (tok/s) | Stddev (tok/s) | 95% CI (Student-t, tok/s) | BPW | File Size |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| `llama.cpp Q4_0` | `5` | **`275.74`** | `0.111` | `[275.61, 275.89]` | `4.7965` | `5.3794` GB |
| `llama.cpp Q4_K_M` | `5` | **`237.30`** | `0.173` | `[237.03, 237.46]` | `5.0656` | `5.6805` GB |
| `mlx-lm 4-bit g64` | `5` | **`200.41`** | `3.717` | `[194.04, 203.27]` | `4.5014` *(text)* | `5.9502` GB *(all)* / `5.0380` GB *(text)* |

### Prefill 8k (`pp8192`)

| Runtime | n (unflagged) | Median (tok/s) | Stddev (tok/s) | 95% CI (Student-t, tok/s) | BPW | File Size |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| `llama.cpp Q4_0` | `5` | **`261.32`** | `0.235` | `[261.09, 261.67]` | `4.7965` | `5.3794` GB |
| `llama.cpp Q4_K_M` | `5` | **`226.49`** | `0.046` | `[226.44, 226.55]` | `5.0656` | `5.6805` GB |
| `mlx-lm 4-bit g64` | `5` | **`195.61`** | `0.210` | `[195.26, 195.79]` | `4.5014` *(text)* | `5.9502` GB *(all)* / `5.0380` GB *(text)* |

### Decode Depth 0 (`tg128`, `d=0`)

| Runtime | n (unflagged) | Median (tok/s) | Stddev (tok/s) | 95% CI (Student-t, tok/s) | BPW | File Size |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| `llama.cpp Q4_0` | `5` | **`30.09`** | `0.029` | `[30.05, 30.12]` | `4.7965` | `5.3794` GB |
| `llama.cpp Q4_K_M` | `5` | **`20.91`** | `0.033` | `[20.86, 20.94]` | `5.0656` | `5.6805` GB |
| `mlx-lm 4-bit g64` | — | — *(not separately run)* | — | — | `4.5014` *(text)* | `5.9502` GB *(all)* / `5.0380` GB *(text)* |

### Decode Depth 1k (`tg128`, `d=1024`)

| Runtime | n (unflagged) | Median (tok/s) | Stddev (tok/s) | 95% CI (Student-t, tok/s) | BPW | File Size |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| `llama.cpp Q4_0` | `5` | **`29.89`** | `0.037` | `[29.85, 29.94]` | `4.7965` | `5.3794` GB |
| `llama.cpp Q4_K_M` | `5` | **`20.83`** | `0.015` | `[20.81, 20.85]` | `5.0656` | `5.6805` GB |
| `mlx-lm 4-bit g64` | `5` | **`34.48`** | `0.804` | `[33.09, 35.09]` | `4.5014` *(text)* | `5.9502` GB *(all)* / `5.0380` GB *(text)* |

### Decode Depth 8k (`tg128`, `d=8192`)

| Runtime | n (unflagged) | Median (tok/s) | Stddev (tok/s) | 95% CI (Student-t, tok/s) | BPW | File Size |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| `llama.cpp Q4_0` | `6` | **`28.06`** | `0.056` | `[28.01, 28.13]` | `4.7965` | `5.3794` GB |
| `llama.cpp Q4_K_M` | `6` | **`19.98`** | `0.009` | `[19.96, 19.98]` | `5.0656` | `5.6805` GB |
| `mlx-lm 4-bit g64` | `5` | **`32.83`** | `0.136` | `[32.62, 32.96]` | `4.5014` *(text)* | `5.9502` GB *(all)* / `5.0380` GB *(text)* |

### BPW-Normalized Throughput & Weight-Streaming Summary

| Regime | `llama.cpp Q4_0` (`tok/s * bpw` / eff. GB/tok) | `llama.cpp Q4_K_M` (`tok/s * bpw` / eff. GB/tok) | `mlx-lm 4-bit g64` (`tok/s * bpw` / eff. GB/tok) |
| --- | --- | --- | --- |
| **Prefill 1k (`pp1024`)** | `1322.64` (`0.0104` GB/tok, `2.89` GB/s @ ub=512) | `1202.10` (`0.0110` GB/tok, `2.62` GB/s @ ub=512) | `902.16` (`0.0098` GB/tok, `1.97` GB/s @ ub=512) |
| **Prefill 8k (`pp8192`)** | `1253.48` (`0.0104` GB/tok, `2.74` GB/s @ ub=512) | `1147.33` (`0.0110` GB/tok, `2.50` GB/s @ ub=512) | `880.54` (`0.0098` GB/tok, `1.92` GB/s @ ub=512) |
| **Decode d=1k (`tg128`)** | `143.40` (`5.3684` GB/tok, `160.50` GB/s (`80.25%` BFU)) | `105.55` (`5.6695` GB/tok, `118.13` GB/s (`59.06%` BFU)) | `155.21` (`5.0380` GB/tok, `173.71` GB/s (`86.85%` BFU)) |
| **Decode d=8k (`tg128`)** | `134.61` (`5.3684` GB/tok, `150.66` GB/s (`75.33%` BFU)) | `101.21` (`5.6695` GB/tok, `113.27` GB/s (`56.63%` BFU)) | `147.81` (`5.0380` GB/tok, `165.43` GB/s (`82.71%` BFU)) |

---

## Prefill Gap Ratios (`llama.cpp / mlx-lm`, Computed from Medians)

| Comparison | Regime | Median Ratio (`llama / mlx`) | Paired-Round Ratio Mean & 95% CI | Conservative Cross-CI Bounds | BPW-Normalized Ratio |
| --- | --- | ---: | --- | --- | ---: |
| `llama.cpp Q4_0` / `mlx-lm 4-bit g64` | **Prefill 1k (`pp1024`)** | **`1.375x`** | `1.388x` (`[1.355x, 1.421x]`, `n=5`) | `[1.355x, 1.421x]` | `1.466x` |
| `llama.cpp Q4_0` / `mlx-lm 4-bit g64` | **Prefill 8k (`pp8192`)** | **`1.335x`** | `1.336x` (`[1.334x, 1.338x]`, `n=5`) | `[1.333x, 1.340x]` | `1.423x` |
| `llama.cpp Q4_K_M` / `mlx-lm 4-bit g64` | **Prefill 1k (`pp1024`)** | **`1.184x`** | `1.194x` (`[1.167x, 1.222x]`, `n=5`) | `[1.166x, 1.223x]` | `1.332x` |
| `llama.cpp Q4_K_M` / `mlx-lm 4-bit g64` | **Prefill 8k (`pp8192`)** | **`1.157x`** | `1.158x` (`[1.156x, 1.160x]`, `n=5`) | `[1.156x, 1.160x]` | `1.302x` |

---

## Swap Gating & Excluded (Flagged) Runs

- **Swap-growth threshold:** `>64.0 MB` (`swap_delta_mb > 64.0`).
- **Thermal criterion:** `thermalState != nominal` (before or after run).
- **Run totals:** `49` total runs (`46` clean, `3` flagged and excluded from all clean aggregates above; every flagged run was retried cleanly on attempt `1`).
- **Pre-measurement baseline telemetry:** thermal `nominal`, memory free `72%`, swap used `6141.69 MB` / `7168.00 MB`, disk free (`~`) `61.00 GiB`.

### Excluded (Flagged) Runs

| Run # | Runtime | Regime | Round | Retry | Samples (tok/s) | Swap Before → After (MB) | Swap Δ (MB) | Thermal (B → A) | Reasons |
| ---: | --- | --- | :---: | :---: | --- | --- | ---: | :---: | --- |
| 4 | `llama_q4_k_m` | `1k_and_d0` | R1 | no (attempt 0) | `prefill_1k:[235.89], decode_0:[18.55]` | `6136.31 → 8235.12` | `+2098.81` | `nominal → nominal` | `swap_delta_mb=2098.81>64.0` |
| 15 | `llama_q4_k_m` | `1k_and_d0` | R3 | no (attempt 0) | `prefill_1k:[233.05], decode_0:[20.33]` | `6701.12 → 7397.94` | `+696.82` | `nominal → nominal` | `swap_delta_mb=696.82>64.0` |
| 30 | `mlx_lm_4bit` | `ctx_8k` | R1 | no (attempt 0) | `prefill_8k:[109.73], decode_8k:[32.68]` | `6305.12 → 7198.38` | `+893.26` | `nominal → nominal` | `swap_delta_mb=893.26>64.0; swap_delta_mb=973.26>64.0` |

---

## Per-Run Log

All `49` runs recorded in `results/m0/reprofile.json` (`run_log_1k`: `27` runs; `run_log_8k`: `22` runs).

| # | Runtime | Regime | Round | Retry | Samples (tok/s) | thermalState (before → after) | Swap before → after (MB) | Swap Δ (MB) | Flagged |
| ---: | --- | --- | :---: | :---: | --- | :---: | --- | ---: | --- |
| 1 | `llama_q4_0` | `1k_and_d0` | R1 | no (0) | `prefill_1k:[275.83], decode_0:[30.13]` | `nominal → nominal` | `6141.69 → 6125.69` | `-16.00` | no |
| 2 | `llama_q4_0` | `decode_1k` | R1 | no (0) | `decode_1k:[29.93]` | `nominal → nominal` | `6125.69 → 6125.69` | `0.00` | no |
| 3 | `mlx_lm_4bit` | `ctx_1k` | R1 | no (0) | `prefill_1k:[192.02], decode_1k:[33.04]` | `nominal → nominal` | `6125.69 → 6136.31` | `+10.62` | no |
| 4 | `llama_q4_k_m` | `1k_and_d0` | R1 | no (0) | `prefill_1k:[235.89], decode_0:[18.55]` | `nominal → nominal` | `6136.31 → 8235.12` | `+2098.81` | **YES** (`swap_delta_mb=2098.81>64.0`) |
| 5 | `llama_q4_k_m` | `1k_and_d0` | R1 | yes (1) | `prefill_1k:[236.99], decode_0:[20.88]` | `nominal → nominal` | `7722.81 → 7317.19` | `-405.62` | no |
| 6 | `llama_q4_k_m` | `decode_1k` | R1 | no (0) | `decode_1k:[20.85]` | `nominal → nominal` | `7317.19 → 7269.19` | `-48.00` | no |
| 7 | `llama_q4_0` | `1k_and_d0` | R2 | no (0) | `prefill_1k:[275.68], decode_0:[30.05]` | `nominal → nominal` | `7269.19 → 7141.19` | `-128.00` | no |
| 8 | `llama_q4_0` | `decode_1k` | R2 | no (0) | `decode_1k:[29.85]` | `nominal → nominal` | `7141.19 → 7109.19` | `-32.00` | no |
| 9 | `mlx_lm_4bit` | `ctx_1k` | R2 | no (0) | `prefill_1k:[200.41], decode_1k:[34.48]` | `nominal → nominal` | `7109.19 → 6813.12` | `-296.07` | no |
| 10 | `llama_q4_k_m` | `1k_and_d0` | R2 | no (0) | `prefill_1k:[237.38], decode_0:[20.91]` | `nominal → nominal` | `6813.12 → 6757.12` | `-56.00` | no |
| 11 | `llama_q4_k_m` | `decode_1k` | R2 | no (0) | `decode_1k:[20.82]` | `nominal → nominal` | `6757.12 → 6757.12` | `0.00` | no |
| 12 | `llama_q4_0` | `1k_and_d0` | R3 | no (0) | `prefill_1k:[275.61], decode_0:[30.06]` | `nominal → nominal` | `6757.12 → 6733.12` | `-24.00` | no |
| 13 | `llama_q4_0` | `decode_1k` | R3 | no (0) | `decode_1k:[29.89]` | `nominal → nominal` | `6733.12 → 6709.12` | `-24.00` | no |
| 14 | `mlx_lm_4bit` | `ctx_1k` | R3 | no (0) | `prefill_1k:[199.88], decode_1k:[33.43]` | `nominal → nominal` | `6709.12 → 6701.12` | `-8.00` | no |
| 15 | `llama_q4_k_m` | `1k_and_d0` | R3 | no (0) | `prefill_1k:[233.05], decode_0:[20.33]` | `nominal → nominal` | `6701.12 → 7397.94` | `+696.82` | **YES** (`swap_delta_mb=696.82>64.0`) |
| 16 | `llama_q4_k_m` | `1k_and_d0` | R3 | yes (1) | `prefill_1k:[237.41], decode_0:[20.94]` | `nominal → nominal` | `7205.69 → 6997.69` | `-208.00` | no |
| 17 | `llama_q4_k_m` | `decode_1k` | R3 | no (0) | `decode_1k:[20.83]` | `nominal → nominal` | `6997.69 → 6917.69` | `-80.00` | no |
| 18 | `llama_q4_0` | `1k_and_d0` | R4 | no (0) | `prefill_1k:[275.89], decode_0:[30.10]` | `nominal → nominal` | `6917.69 → 6813.69` | `-104.00` | no |
| 19 | `llama_q4_0` | `decode_1k` | R4 | no (0) | `decode_1k:[29.93]` | `nominal → nominal` | `6813.69 → 6805.69` | `-8.00` | no |
| 20 | `mlx_lm_4bit` | `ctx_1k` | R4 | no (0) | `prefill_1k:[200.52], decode_1k:[34.75]` | `nominal → nominal` | `6805.69 → 6805.69` | `0.00` | no |
| 21 | `llama_q4_k_m` | `1k_and_d0` | R4 | no (0) | `prefill_1k:[237.17], decode_0:[20.91]` | `nominal → nominal` | `6805.69 → 6693.62` | `-112.07` | no |
| 22 | `llama_q4_k_m` | `decode_1k` | R4 | no (0) | `decode_1k:[20.80]` | `nominal → nominal` | `6693.62 → 6629.62` | `-64.00` | no |
| 23 | `llama_q4_0` | `1k_and_d0` | R5 | no (0) | `prefill_1k:[275.74], decode_0:[30.09]` | `nominal → nominal` | `6629.62 → 6629.62` | `0.00` | no |
| 24 | `llama_q4_0` | `decode_1k` | R5 | no (0) | `decode_1k:[29.87]` | `nominal → nominal` | `6629.62 → 6629.62` | `0.00` | no |
| 25 | `mlx_lm_4bit` | `ctx_1k` | R5 | no (0) | `prefill_1k:[200.45], decode_1k:[34.78]` | `nominal → nominal` | `6629.62 → 6573.56` | `-56.06` | no |
| 26 | `llama_q4_k_m` | `1k_and_d0` | R5 | no (0) | `prefill_1k:[237.30], decode_0:[20.85]` | `nominal → nominal` | `6573.56 → 6565.56` | `-8.00` | no |
| 27 | `llama_q4_k_m` | `decode_1k` | R5 | no (0) | `decode_1k:[20.84]` | `nominal → nominal` | `6565.56 → 6541.56` | `-24.00` | no |
| 28 | `llama_q4_0` | `prefill_8k` | R1 | no (0) | `prefill_8k:[261.79]` | `nominal → nominal` | `6509.56 → 6453.50` | `-56.06` | no |
| 29 | `llama_q4_0` | `decode_8k` | R1 | no (0) | `decode_8k:[27.99, 28.06]` | `nominal → nominal` | `6453.50 → 6305.12` | `-148.38` | no |
| 30 | `mlx_lm_4bit` | `ctx_8k` | R1 | no (0) | `prefill_8k:[109.73], decode_8k:[32.68]` | `nominal → nominal` | `6305.12 → 7198.38` | `+893.26` | **YES** (`swap_delta_mb=893.26>64.0; swap_delta_mb=973.26>64.0`) |
| 31 | `mlx_lm_4bit` | `ctx_8k` | R1 | yes (1) | `prefill_8k:[195.72], decode_8k:[32.83]` | `nominal → nominal` | `7166.38 → 6990.38` | `-176.00` | no |
| 32 | `llama_q4_k_m` | `prefill_8k` | R1 | no (0) | `prefill_8k:[226.46]` | `nominal → nominal` | `6990.38 → 6830.38` | `-160.00` | no |
| 33 | `llama_q4_k_m` | `decode_8k` | R1 | no (0) | `decode_8k:[19.96, 19.98]` | `nominal → nominal` | `6830.38 → 6798.38` | `-32.00` | no |
| 34 | `llama_q4_0` | `prefill_8k` | R2 | no (0) | `prefill_8k:[261.18]` | `nominal → nominal` | `6798.38 → 6774.38` | `-24.00` | no |
| 35 | `mlx_lm_4bit` | `ctx_8k` | R2 | no (0) | `prefill_8k:[195.62], decode_8k:[32.56]` | `nominal → nominal` | `6774.38 → 6686.38` | `-88.00` | no |
| 36 | `llama_q4_k_m` | `prefill_8k` | R2 | no (0) | `prefill_8k:[226.45]` | `nominal → nominal` | `6686.38 → 6646.38` | `-40.00` | no |
| 37 | `llama_q4_0` | `prefill_8k` | R3 | no (0) | `prefill_8k:[261.33]` | `nominal → nominal` | `6646.38 → 6518.38` | `-128.00` | no |
| 38 | `llama_q4_0` | `decode_8k` | R3 | no (0) | `decode_8k:[28.05, 28.15]` | `nominal → nominal` | `6518.38 → 6486.38` | `-32.00` | no |
| 39 | `mlx_lm_4bit` | `ctx_8k` | R3 | no (0) | `prefill_8k:[195.18], decode_8k:[32.89]` | `nominal → nominal` | `6486.38 → 6331.12` | `-155.26` | no |
| 40 | `llama_q4_k_m` | `prefill_8k` | R3 | no (0) | `prefill_8k:[226.57]` | `nominal → nominal` | `6331.12 → 6331.12` | `0.00` | no |
| 41 | `llama_q4_k_m` | `decode_8k` | R3 | no (0) | `decode_8k:[19.97, 19.98]` | `nominal → nominal` | `6331.12 → 6315.12` | `-16.00` | no |
| 42 | `llama_q4_0` | `prefill_8k` | R4 | no (0) | `prefill_8k:[261.29]` | `nominal → nominal` | `6315.12 → 6299.12` | `-16.00` | no |
| 43 | `mlx_lm_4bit` | `ctx_8k` | R4 | no (0) | `prefill_8k:[195.49], decode_8k:[32.87]` | `nominal → nominal` | `6299.12 → 6291.06` | `-8.06` | no |
| 44 | `llama_q4_k_m` | `prefill_8k` | R4 | no (0) | `prefill_8k:[226.51]` | `nominal → nominal` | `6291.06 → 6235.06` | `-56.00` | no |
| 45 | `llama_q4_0` | `prefill_8k` | R5 | no (0) | `prefill_8k:[261.32]` | `nominal → nominal` | `6235.06 → 6211.06` | `-24.00` | no |
| 46 | `llama_q4_0` | `decode_8k` | R5 | no (0) | `decode_8k:[28.04, 28.12]` | `nominal → nominal` | `6211.06 → 6195.06` | `-16.00` | no |
| 47 | `mlx_lm_4bit` | `ctx_8k` | R5 | no (0) | `prefill_8k:[195.61], decode_8k:[32.81]` | `nominal → nominal` | `6195.06 → 6187.06` | `-8.00` | no |
| 48 | `llama_q4_k_m` | `prefill_8k` | R5 | no (0) | `prefill_8k:[226.49]` | `nominal → nominal` | `6187.06 → 6187.06` | `0.00` | no |
| 49 | `llama_q4_k_m` | `decode_8k` | R5 | no (0) | `decode_8k:[19.98, 19.99]` | `nominal → nominal` | `6187.06 → 6171.06` | `-16.00` | no |

---

## Versions & Artifacts

| Component | Version / Source | Recorded In |
| --- | --- | --- |
| `mlx-lm` | `0.32.2` | `requirements.lock` |
| `mlx` / `mlx-metal` | `0.33.0` / `0.33.0` | `requirements.lock` |
| `llama.cpp` | source commit `6ea86e8` (`6ea86e84164929ef675bc0dbbfaef131f9117427`, Metal Release build at `tmp/llama.cpp/build_clt/bin/llama-bench`) | `results/m0/reprofile.json` (`llama_bench_bin`), `results/m0/target.md` |
| macOS | macOS 27.3.1 (build `26C91`) | `machine.json` |
| Python | `3.13.13` (`.venv/bin/python`) | `.venv` runtime |
| Hardware | `Apple M1 Pro` (`MacBookPro18,1`), `16`-core Apple7 GPU, `16` GB unified memory (`B_peak=200 GB/s`, `F_peak=5.3 TFLOP/s` FP16/BF16) | `results/m0/reprofile.json`, `machine.json` |
| Raw JSON | `results/m0/reprofile.json` | repo |

---

## Per-op breakdown

pending (follow-up commit).
