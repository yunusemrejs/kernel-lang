# M0 Step A — Lower-Swap Re-Profile of Qwen3.5-9B on Apple M1 Pro

> **Verdict:** **`CONTINUE_M1`** — M1 proceeds: format-matched close-pair prefill gap (llama.cpp Q4_0 / mlx-lm 4-bit g64) is 1.375x at 1k and 1.335x at 8k — both >= 1.15x threshold under low-swap nominal-thermal re-profiling.
>
> **Thermal Gating Disclosure:** Thermal gating is `ProcessInfo.thermalState` only; GPU-frequency gating via powermetrics is unavailable (no sudo).
>
> **Formatting Disclosure:** All reported decimals are truncated toward zero via `harness/stats.py:fmt_trunc` (`ROUND_DOWN`, never rounded up). 95% confidence intervals use the exact Student-t method from `harness/stats.py:summarize_series`. Flagged runs (`swap_delta > 64 MB` or `thermalState != nominal`) are reported separately and never silently mixed into clean aggregates.

---

## 1. Format Match & Effective Bits-Per-Weight (BPW)

| Artifact | Format | File Size (GB) | Tensor Data (GB) | Logical Params | Tensor BPW | File BPW | Δ BPW vs MLX | Within 0.3 BPW? |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Qwen3.5-9B-Q4_0.gguf` | GGUF `Q4_0` | `5.3794` | `5.3684` | `8,953,803,264` | `4.7965` | `4.8063` | `0.2951` | **YES** |
| `Qwen3.5-9B-Q4_K_M.gguf` | GGUF `Q4_K_M` | `5.6805` | `5.6695` | `8,953,803,264` | `5.0656` | `5.0754` | `0.5642` | **NO** |
| `Qwen3.5-9B-MLX-4bit` | MLX 4-bit affine `g=64` | `5.9502` *(all)* / `5.0380` *(text)* | `5.0380` *(text)* | `8,953,803,264` *(text)* | `4.5014` | `5.0587` *(all)* | `0.0000` | baseline |

**Format Match Note:** `Q4_0` tensor BPW (`4.7965`) is within `0.3` bpw of MLX 4-bit `g=64` text BPW (`4.5014`, Δ=`0.2951` bpw). `Q4_K_M` (`5.0656` bpw, Δ=`0.5642` bpw) exceeds `0.3` bpw, so BPW-normalized numbers are also reported below.

---

## 2. Clean End-to-End Runtime Comparison (Alternating Rounds, Prompt Caching OFF)

Each cell shows **median tok/s** (`sd`, Student-t **95% CI** `[low, high]`, `n` clean / `flagged`), plus format `bpw` and file size.

| Regime | `llama.cpp` Metal `Q4_0` (`4.7965` bpw, `5.379` GB) | `llama.cpp` Metal `Q4_K_M` (`5.0656` bpw, `5.680` GB) | `mlx-lm` 4-bit `g=64` (`4.5014` bpw text, `5.950` GB / `5.038` GB text) |
| --- | --- | --- | --- |
| **Prefill 1k (`pp1024`)** | **`275.74`** tok/s (sd `0.11`, 95% CI `[275.61, 275.89]`, `n=5` clean / `0` flagged; `4.796` bpw, `5.379` GB) | **`237.30`** tok/s (sd `0.17`, 95% CI `[237.03, 237.46]`, `n=5` clean / `2` flagged; `5.065` bpw, `5.680` GB) | **`200.41`** tok/s (sd `3.71`, 95% CI `[194.04, 203.27]`, `n=5` clean / `0` flagged; `4.501` bpw, `5.950` GB) |
| **Prefill 8k (`pp8192`)** | **`261.32`** tok/s (sd `0.23`, 95% CI `[261.09, 261.67]`, `n=5` clean / `0` flagged; `4.796` bpw, `5.379` GB) | **`226.49`** tok/s (sd `0.04`, 95% CI `[226.44, 226.55]`, `n=5` clean / `0` flagged; `5.065` bpw, `5.680` GB) | **`195.61`** tok/s (sd `0.21`, 95% CI `[195.26, 195.79]`, `n=5` clean / `1` flagged; `4.501` bpw, `5.950` GB) |
| **Decode d=0 (`tg128`)** | **`30.09`** tok/s (sd `0.02`, 95% CI `[30.05, 30.12]`, `n=5` clean / `0` flagged; `4.796` bpw, `5.379` GB) | **`20.91`** tok/s (sd `0.03`, 95% CI `[20.86, 20.94]`, `n=5` clean / `2` flagged; `5.065` bpw, `5.680` GB) | — |
| **Decode d=1k (`tg128`)** | **`29.89`** tok/s (sd `0.03`, 95% CI `[29.85, 29.94]`, `n=5` clean / `0` flagged; `4.796` bpw, `5.379` GB) | **`20.83`** tok/s (sd `0.01`, 95% CI `[20.81, 20.85]`, `n=5` clean / `0` flagged; `5.065` bpw, `5.680` GB) | **`34.48`** tok/s (sd `0.80`, 95% CI `[33.09, 35.09]`, `n=5` clean / `0` flagged; `4.501` bpw, `5.950` GB) |
| **Decode d=8k (`tg128`)** | **`28.06`** tok/s (sd `0.05`, 95% CI `[28.01, 28.13]`, `n=6` clean / `0` flagged; `4.796` bpw, `5.379` GB) | **`19.98`** tok/s (sd `0.00`, 95% CI `[19.96, 19.98]`, `n=6` clean / `0` flagged; `5.065` bpw, `5.680` GB) | **`32.83`** tok/s (sd `0.13`, 95% CI `[32.62, 32.96]`, `n=5` clean / `1` flagged; `4.501` bpw, `5.950` GB) |

### BPW-Normalized Throughput & Weight-Streaming Comparison

| Regime | `llama.cpp Q4_0` (`tok/s * bpw` / eff. GB/tok) | `llama.cpp Q4_K_M` (`tok/s * bpw` / eff. GB/tok) | `mlx-lm 4-bit g64` (`tok/s * bpw` / eff. GB/tok) |
| --- | --- | --- | --- |
| **Prefill 1k (`pp1024`)** | `1322.64` (`0.0104` GB/tok, `2.89` GB/s @ ub=512) | `1202.10` (`0.0110` GB/tok, `2.62` GB/s @ ub=512) | `902.16` (`0.0098` GB/tok, `1.97` GB/s @ ub=512) |
| **Prefill 8k (`pp8192`)** | `1253.48` (`0.0104` GB/tok, `2.74` GB/s @ ub=512) | `1147.33` (`0.0110` GB/tok, `2.50` GB/s @ ub=512) | `880.54` (`0.0098` GB/tok, `1.92` GB/s @ ub=512) |
| **Decode d=1k (`tg128`)** | `143.40` (`5.3684` GB/tok, `160.50` GB/s (`80.25%` BFU)) | `105.55` (`5.6695` GB/tok, `118.13` GB/s (`59.06%` BFU)) | `155.21` (`5.0380` GB/tok, `173.71` GB/s (`86.85%` BFU)) |
| **Decode d=8k (`tg128`)** | `134.61` (`5.3684` GB/tok, `150.66` GB/s (`75.33%` BFU)) | `101.21` (`5.6695` GB/tok, `113.27` GB/s (`56.63%` BFU)) | `147.81` (`5.0380` GB/tok, `165.43` GB/s (`82.71%` BFU)) |

---

## 3. Prefill Gap Ratio (`llama.cpp / mlx-lm`) & Decision Rule

| Comparison | Regime | Median Ratio (`llama / mlx`) | Paired Round Ratio Mean & Student-t 95% CI | Conservative Cross-CI Bounds | BPW-Normalized Ratio |
| --- | --- | ---: | --- | --- | ---: |
| `llama.cpp Q4_0` / `mlx-lm` | **Prefill 1k (`pp1024`)** | **`1.375x`** | `1.388x` (`[1.355x, 1.421x]`, `n=5`) | `[1.355x, 1.421x]` | `1.466x` |
| `llama.cpp Q4_0` / `mlx-lm` | **Prefill 8k (`pp8192`)** | **`1.335x`** | `1.336x` (`[1.334x, 1.338x]`, `n=5`) | `[1.333x, 1.340x]` | `1.423x` |
| `llama.cpp Q4_0` / `mlx-lm` | **Decode 1k (`tg128`)** | **`0.867x`** | `0.877x` (`[0.850x, 0.903x]`, `n=5`) | `[0.850x, 0.904x]` | `0.923x` |
| `llama.cpp Q4_0` / `mlx-lm` | **Decode 8k (`tg128`)** | **`0.854x`** | `0.854x` (`[0.851x, 0.857x]`, `n=3`) | `[0.849x, 0.862x]` | `0.910x` |
| `llama.cpp Q4_K_M` / `mlx-lm` | **Prefill 1k (`pp1024`)** | **`1.184x`** | `1.194x` (`[1.167x, 1.222x]`, `n=5`) | `[1.166x, 1.223x]` | `1.332x` |
| `llama.cpp Q4_K_M` / `mlx-lm` | **Prefill 8k (`pp8192`)** | **`1.157x`** | `1.158x` (`[1.156x, 1.160x]`, `n=5`) | `[1.156x, 1.160x]` | `1.302x` |
| `llama.cpp Q4_K_M` / `mlx-lm` | **Decode 1k (`tg128`)** | **`0.604x`** | `0.611x` (`[0.592x, 0.629x]`, `n=5`) | `[0.593x, 0.629x]` | `0.680x` |
| `llama.cpp Q4_K_M` / `mlx-lm` | **Decode 8k (`tg128`)** | **`0.608x`** | `0.608x` (`[0.606x, 0.610x]`, `n=3`) | `[0.605x, 0.612x]` | `0.684x` |

**Decision Rule Applied (close pair `llama.cpp Q4_0` vs `mlx-lm 4-bit g64`; M1 proceeds unless Q4_0-vs-MLX prefill gap `< 1.15x`):** **`CONTINUE_M1`** — M1 proceeds: format-matched close-pair prefill gap (llama.cpp Q4_0 / mlx-lm 4-bit g64) is 1.375x at 1k and 1.335x at 8k — both >= 1.15x threshold under low-swap nominal-thermal re-profiling.

---

## 4. Telemetry, Heavy Processes & Flagged Runs

### Pre-Measurement Heavy Processes (RSS Snapshot)

- **Thermal:** `nominal` | **Memory Free %:** `72%` | **Swap Used:** `6141.69 MB` / `7168.00 MB` | **Disk Free (`~`):** `61.00 GiB`
- **GPU-frequency gating:** `powermetrics` unavailable (no sudo); `ProcessInfo.thermalState` only.

| PID | RSS (MB) | Process |
| ---: | ---: | --- |
| `32790` | `1571.0` | `language_server` |
| `32806` | `613.8` | `Antigravity Helper (Renderer)` |
| `54324` | `236.8` | `agy` |
| `490` | `229.6` | `Google Chrome` |
| `23047` | `215.3` | `Grok Bot Helper (Renderer)` |
| `54785` | `203.1` | `agy` |
| `23008` | `152.0` | `Grok Bot` |
| `89908` | `105.5` | `Google Chrome Helper (Aperitif Renderer)` |

### Per-Run Telemetry Log (`49` total runs: `46` clean, `3` flagged)

| Round | Runtime | Regime | Attempt | Samples (tok/s) | Thermal (B→A) | Mem Free % (B→A) | Swap MB (B→A, Δ) | Status |
| :---: | --- | --- | :---: | --- | :---: | :---: | --- | --- |
| R1 | `llama_q4_0` | `1k_and_d0` | 0 | `prefill_1k:[275.83], decode_0:[30.13]` | `nominal→nominal` | `72%→55%` | `6141.6→6125.6` (Δ `-16.0`) | clean |
| R1 | `llama_q4_0` | `decode_1k` | 0 | `decode_1k:[29.93]` | `nominal→nominal` | `67%→50%` | `6125.6→6125.6` (Δ `0.0`) | clean |
| R1 | `mlx_lm_4bit` | `ctx_1k` | 0 | `prefill_1k:[192.02], decode_1k:[33.04]` | `nominal→nominal` | `66%→33%` | `6125.6→6136.3` (Δ `10.6`) | clean |
| R1 | `llama_q4_k_m` | `1k_and_d0` | 0 | `prefill_1k:[235.89], decode_0:[18.55]` | `nominal→nominal` | `63%→48%` | `6136.3→8235.1` (Δ `2098.8`) | **FLAGGED** (`swap_delta_mb=2098.81>64.0`) |
| R1 | `llama_q4_k_m` | `1k_and_d0` | 1 | `prefill_1k:[236.99], decode_0:[20.88]` | `nominal→nominal` | `76%→61%` | `7722.8→7317.1` (Δ `-405.6`) | clean |
| R1 | `llama_q4_k_m` | `decode_1k` | 0 | `decode_1k:[20.85]` | `nominal→nominal` | `79%→61%` | `7317.1→7269.1` (Δ `-48.0`) | clean |
| R2 | `llama_q4_0` | `1k_and_d0` | 0 | `prefill_1k:[275.68], decode_0:[30.05]` | `nominal→nominal` | `80%→62%` | `7269.1→7141.1` (Δ `-128.0`) | clean |
| R2 | `llama_q4_0` | `decode_1k` | 0 | `decode_1k:[29.85]` | `nominal→nominal` | `76%→73%` | `7141.1→7109.1` (Δ `-32.0`) | clean |
| R2 | `mlx_lm_4bit` | `ctx_1k` | 0 | `prefill_1k:[200.41], decode_1k:[34.48]` | `nominal→nominal` | `78%→37%` | `7109.1→6813.1` (Δ `-296.0`) | clean |
| R2 | `llama_q4_k_m` | `1k_and_d0` | 0 | `prefill_1k:[237.38], decode_0:[20.91]` | `nominal→nominal` | `74%→68%` | `6813.1→6757.1` (Δ `-56.0`) | clean |
| R2 | `llama_q4_k_m` | `decode_1k` | 0 | `decode_1k:[20.82]` | `nominal→nominal` | `77%→57%` | `6757.1→6757.1` (Δ `0.0`) | clean |
| R3 | `llama_q4_0` | `1k_and_d0` | 0 | `prefill_1k:[275.61], decode_0:[30.06]` | `nominal→nominal` | `78%→62%` | `6757.1→6733.1` (Δ `-24.0`) | clean |
| R3 | `llama_q4_0` | `decode_1k` | 0 | `decode_1k:[29.89]` | `nominal→nominal` | `76%→59%` | `6733.1→6709.1` (Δ `-24.0`) | clean |
| R3 | `mlx_lm_4bit` | `ctx_1k` | 0 | `prefill_1k:[199.88], decode_1k:[33.43]` | `nominal→nominal` | `78%→43%` | `6709.1→6701.1` (Δ `-8.0`) | clean |
| R3 | `llama_q4_k_m` | `1k_and_d0` | 0 | `prefill_1k:[233.05], decode_0:[20.33]` | `nominal→nominal` | `70%→55%` | `6701.1→7397.9` (Δ `696.8`) | **FLAGGED** (`swap_delta_mb=696.82>64.0`) |
| R3 | `llama_q4_k_m` | `1k_and_d0` | 1 | `prefill_1k:[237.41], decode_0:[20.94]` | `nominal→nominal` | `35%→59%` | `7205.6→6997.6` (Δ `-208.0`) | clean |
| R3 | `llama_q4_k_m` | `decode_1k` | 0 | `decode_1k:[20.83]` | `nominal→nominal` | `78%→59%` | `6997.6→6917.6` (Δ `-80.0`) | clean |
| R4 | `llama_q4_0` | `1k_and_d0` | 0 | `prefill_1k:[275.89], decode_0:[30.10]` | `nominal→nominal` | `80%→61%` | `6917.6→6813.6` (Δ `-104.0`) | clean |
| R4 | `llama_q4_0` | `decode_1k` | 0 | `decode_1k:[29.93]` | `nominal→nominal` | `76%→55%` | `6813.6→6805.6` (Δ `-8.0`) | clean |
| R4 | `mlx_lm_4bit` | `ctx_1k` | 0 | `prefill_1k:[200.52], decode_1k:[34.75]` | `nominal→nominal` | `77%→45%` | `6805.6→6805.6` (Δ `0.0`) | clean |
| R4 | `llama_q4_k_m` | `1k_and_d0` | 0 | `prefill_1k:[237.17], decode_0:[20.91]` | `nominal→nominal` | `74%→64%` | `6805.6→6693.6` (Δ `-112.0`) | clean |
| R4 | `llama_q4_k_m` | `decode_1k` | 0 | `decode_1k:[20.80]` | `nominal→nominal` | `78%→62%` | `6693.6→6629.6` (Δ `-64.0`) | clean |
| R5 | `llama_q4_0` | `1k_and_d0` | 0 | `prefill_1k:[275.74], decode_0:[30.09]` | `nominal→nominal` | `79%→54%` | `6629.6→6629.6` (Δ `0.0`) | clean |
| R5 | `llama_q4_0` | `decode_1k` | 0 | `decode_1k:[29.87]` | `nominal→nominal` | `74%→54%` | `6629.6→6629.6` (Δ `0.0`) | clean |
| R5 | `mlx_lm_4bit` | `ctx_1k` | 0 | `prefill_1k:[200.45], decode_1k:[34.78]` | `nominal→nominal` | `74%→34%` | `6629.6→6573.5` (Δ `-56.0`) | clean |
| R5 | `llama_q4_k_m` | `1k_and_d0` | 0 | `prefill_1k:[237.30], decode_0:[20.85]` | `nominal→nominal` | `70%→70%` | `6573.5→6565.5` (Δ `-8.0`) | clean |
| R5 | `llama_q4_k_m` | `decode_1k` | 0 | `decode_1k:[20.84]` | `nominal→nominal` | `73%→57%` | `6565.5→6541.5` (Δ `-24.0`) | clean |
| R1 | `llama_q4_0` | `prefill_8k` | 0 | `prefill_8k:[261.79]` | `nominal→nominal` | `76%→62%` | `6509.5→6453.5` (Δ `-56.0`) | clean |
| R1 | `llama_q4_0` | `decode_8k` | 0 | `decode_8k:[27.99,28.06]` | `nominal→nominal` | `80%→63%` | `6453.5→6305.1` (Δ `-148.3`) | clean |
| R1 | `mlx_lm_4bit` | `ctx_8k` | 0 | `prefill_8k:[109.73], decode_8k:[32.68]` | `nominal→nominal` | `78%→58%` | `6305.1→7198.3` (Δ `893.2`) | **FLAGGED** (`swap_delta_mb=893.26>64.0; swap_delta_mb=973.26>64.0`) |
| R1 | `mlx_lm_4bit` | `ctx_8k` | 1 | `prefill_8k:[195.72], decode_8k:[32.83]` | `nominal→nominal` | `80%→53%` | `7166.3→6990.3` (Δ `-176.0`) | clean |
| R1 | `llama_q4_k_m` | `prefill_8k` | 0 | `prefill_8k:[226.46]` | `nominal→nominal` | `79%→72%` | `6990.3→6830.3` (Δ `-160.0`) | clean |
| R1 | `llama_q4_k_m` | `decode_8k` | 0 | `decode_8k:[19.96,19.98]` | `nominal→nominal` | `82%→72%` | `6830.3→6798.3` (Δ `-32.0`) | clean |
| R2 | `llama_q4_0` | `prefill_8k` | 0 | `prefill_8k:[261.18]` | `nominal→nominal` | `82%→64%` | `6798.3→6774.3` (Δ `-24.0`) | clean |
| R2 | `mlx_lm_4bit` | `ctx_8k` | 0 | `prefill_8k:[195.62], decode_8k:[32.56]` | `nominal→nominal` | `79%→45%` | `6774.3→6686.3` (Δ `-88.0`) | clean |
| R2 | `llama_q4_k_m` | `prefill_8k` | 0 | `prefill_8k:[226.45]` | `nominal→nominal` | `80%→57%` | `6686.3→6646.3` (Δ `-40.0`) | clean |
| R3 | `llama_q4_0` | `prefill_8k` | 0 | `prefill_8k:[261.33]` | `nominal→nominal` | `80%→61%` | `6646.3→6518.3` (Δ `-128.0`) | clean |
| R3 | `llama_q4_0` | `decode_8k` | 0 | `decode_8k:[28.05,28.15]` | `nominal→nominal` | `77%→64%` | `6518.3→6486.3` (Δ `-32.0`) | clean |
| R3 | `mlx_lm_4bit` | `ctx_8k` | 0 | `prefill_8k:[195.18], decode_8k:[32.89]` | `nominal→nominal` | `80%→41%` | `6486.3→6331.1` (Δ `-155.2`) | clean |
| R3 | `llama_q4_k_m` | `prefill_8k` | 0 | `prefill_8k:[226.57]` | `nominal→nominal` | `77%→60%` | `6331.1→6331.1` (Δ `0.0`) | clean |
| R3 | `llama_q4_k_m` | `decode_8k` | 0 | `decode_8k:[19.97,19.98]` | `nominal→nominal` | `78%→64%` | `6331.1→6315.1` (Δ `-16.0`) | clean |
| R4 | `llama_q4_0` | `prefill_8k` | 0 | `prefill_8k:[261.29]` | `nominal→nominal` | `79%→59%` | `6315.1→6299.1` (Δ `-16.0`) | clean |
| R4 | `mlx_lm_4bit` | `ctx_8k` | 0 | `prefill_8k:[195.49], decode_8k:[32.87]` | `nominal→nominal` | `76%→39%` | `6299.1→6291.0` (Δ `-8.0`) | clean |
| R4 | `llama_q4_k_m` | `prefill_8k` | 0 | `prefill_8k:[226.51]` | `nominal→nominal` | `75%→60%` | `6291.0→6235.0` (Δ `-56.0`) | clean |
| R5 | `llama_q4_0` | `prefill_8k` | 0 | `prefill_8k:[261.32]` | `nominal→nominal` | `78%→59%` | `6235.0→6211.0` (Δ `-24.0`) | clean |
| R5 | `llama_q4_0` | `decode_8k` | 0 | `decode_8k:[28.04,28.12]` | `nominal→nominal` | `76%→63%` | `6211.0→6195.0` (Δ `-16.0`) | clean |
| R5 | `mlx_lm_4bit` | `ctx_8k` | 0 | `prefill_8k:[195.61], decode_8k:[32.81]` | `nominal→nominal` | `77%→40%` | `6195.0→6187.0` (Δ `-8.0`) | clean |
| R5 | `llama_q4_k_m` | `prefill_8k` | 0 | `prefill_8k:[226.49]` | `nominal→nominal` | `76%→58%` | `6187.0→6187.0` (Δ `0.0`) | clean |
| R5 | `llama_q4_k_m` | `decode_8k` | 0 | `decode_8k:[19.98,19.99]` | `nominal→nominal` | `74%→64%` | `6187.0→6171.0` (Δ `-16.0`) | clean |

### Flagged Runs Summary (Excluded from Clean Aggregates Above)

| Runtime | Regime | Flagged Samples (tok/s) | Median (Flagged) |
| --- | --- | --- | ---: |
| `llama_q4_k_m` | `prefill_1k` | `[235.89, 233.05]` | `234.47` |
| `llama_q4_k_m` | `decode_0` | `[18.55, 20.33]` | `19.44` |
| `mlx_lm_4bit` | `prefill_8k` | `[109.73]` | `109.73` |
| `mlx_lm_4bit` | `decode_8k` | `[32.68]` | `32.68` |

---

## 5. Per-Op Matched Breakdown: `llama.cpp` Metal `MUL_MAT` (`test-backend-ops`) vs MLX `quantized_matmul`

All three formats have identical per-tensor weight density (`4.50 bpw`: `Q4_0`=18B/32, `Q4_K`=144B/256, `MLX 4-bit affine g=64`=36B/64). `llama.cpp` uses `F32` activations/outputs; MLX uses `bfloat16` activations/outputs. M1 Pro peak: `5.3 TFLOP/s` FP16/BF16, `200 GB/s` DRAM.

### Token Count `M = 1024` *(Original Sequential Run — Retained with Noise Note)*

> **Noise Note (Original `M = 1024` MLX Run):** In the original run below, MLX `quantized_matmul` drifted on later trials (`hidden_square` trials: `[12604.0, 23607.0, 24486.0, 20389.0, 25261.8] us`, sd `5186.9 us`; `qkv_and_q_proj` sd `5623.1 us`; `ffn_down` sd `4497.6 us`) because `inner=1` single dispatches were separated by multi-subprocess telemetry captures, letting GPU clocks drop between trials. The original table is retained below untouched; see the corrected cross-runtime ABBA `M = 1024` table immediately following it.

| Projection Shape (`K → N`, ops/model) | `llama.cpp Q4_0` (`us/op` / `TFLOP/s` / `GB/s`) | `llama.cpp Q4_K` (`us/op` / `TFLOP/s` / `GB/s`) | `MLX 4-bit g64` (`us/op`, 95% CI / `TFLOP/s` / `GB/s`) | Ratio (`MLX us / Q4_0 us`) | Ratio (`MLX us / Q4_K us`) |
| --- | --- | --- | --- | ---: | ---: |
| `ffn_gate_up` (`4096→12288`, `×64`) | `24609.8 us` (sd `10.9`) · `4.188 TF/s` · `3.87 GB/s` | `28177.4 us` (sd `6.8`) · `3.658 TF/s` · `3.38 GB/s` | `37036.1 us` (`[36713.6, 37139.9]`) · `2.783 TF/s` · `1.67 GB/s` | **`1.504x`** | **`1.314x`** |
| `ffn_down` (`12288→4096`, `×32`) | `25509.9 us` (sd `42.2`) · `4.040 TF/s` · `3.74 GB/s` | `29844.0 us` (sd `277.5`) · `3.453 TF/s` · `3.19 GB/s` | `45108.4 us` (`[37288.9, 48458.0]`) · `2.285 TF/s` · `1.37 GB/s` | **`1.768x`** | **`1.511x`** |
| `qkv_and_q_proj` (`4096→8192`, `×32`) | `16373.7 us` (sd `4.6`) · `4.196 TF/s` · `4.22 GB/s` | `18779.6 us` (sd `8.8`) · `3.659 TF/s` · `3.68 GB/s` | `36865.8 us` (`[27595.8, 41559.8]`) · `1.864 TF/s` · `1.19 GB/s` | **`2.251x`** | **`1.963x`** |
| `hidden_square` (`4096→4096`, `×56`) | `8203.3 us` (sd `3.2`) · `4.188 TF/s` · `5.24 GB/s` | `9400.8 us` (sd `3.4`) · `3.654 TF/s` · `4.57 GB/s` | `23607.0 us` (`[14829.1, 27709.9]`) · `1.455 TF/s` · `1.11 GB/s` | **`2.877x`** | **`2.511x`** |
| `full_attn_kv` (`4096→1024`, `×16`) | `2086.8 us` (sd `1.2`) · `4.116 TF/s` · `11.17 GB/s` | `2397.1 us` (sd `0.9`) · `3.583 TF/s` · `9.73 GB/s` | `4319.5 us` (`[3383.3, 4815.9]`) · `1.988 TF/s` · `2.97 GB/s` | **`2.069x`** | **`1.801x`** |
| `linear_attn_ab` (`4096→32`, `×48`) | `200.5 us` (sd `1.6`) · `1.338 TF/s` · `84.68 GB/s` | `235.7 us` (sd `0.8`) · `1.138 TF/s` · `72.02 GB/s` | `283.2 us` (`[202.8, 358.2]`) · `0.947 TF/s` · `30.10 GB/s` | **`1.412x`** | **`1.201x`** |
| **Weighted 32-Layer Total (`248` ops)** | **`3417.71 ms`** · `4.145 TF/s` (`78.22%` MFU) | **`3935.43 ms`** · `3.600 TF/s` (`67.93%` MFU) | **`6398.19 ms`** · `2.214 TF/s` (`41.78%` MFU) | **`1.872x`** | **`1.625x`** |

### Token Count `M = 1024` — Re-Run (Cross-Runtime ABBA Interleaved, Steady-State Warmup)

> **Methodology:** True cross-runtime ABBA interleaving (3 cycles of [llama.cpp Q4_0, MLX forward, MLX reverse, llama.cpp Q4_0], interleaved with 1 llama.cpp Q4_K per cycle). MLX pre-allocates all 6 shapes (~120 MB) and runs steady-state GPU warmup + batched inner dispatches per shape with zero subprocess telemetry pauses between warmup and measurement.
>
> **Telemetry (Before → After):** Thermal `nominal → nominal` (`ProcessInfo.thermalState` only; GPU-frequency gating via `powermetrics` unavailable, no sudo) | `memory_pressure -Q` free `68% → 59%` | `sysctl vm.swapusage` used `5456.75 MB → 4858.81 MB` (Δ `-597.94 MB`, `swap_growth_flagged = False`, `0/15` flagged trials).

#### New Interleaved `M = 1024` Table (`llama.cpp` `Q4_0` `n=6`, `llama.cpp` `Q4_K` `n=3`, `MLX 4-bit g64` `n=6`)

| Projection Shape (`K → N`, ops/model) | `llama.cpp Q4_0` (`us/op`, sd, 95% CI / `TF/s`) | `llama.cpp Q4_K` (`us/op`, sd, 95% CI / `TF/s`) | `MLX 4-bit g64` (`us/op`, sd, 95% CI / `TF/s`) | Ratio (`MLX / Q4_0`) | Ratio (`MLX / Q4_K`) | Δ MLX Med vs Old Drifted |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `ffn_gate_up` (`4096→12288`, `×64`) | `24928.2 us` (sd `334.7`, CI `[24552.3, 25254.9]`) · `4.135 TF/s` | `28510.9 us` (sd `237.6`, CI `[27800.9, 28981.6]`) · `3.615 TF/s` | `36674.3 us` (sd `371.9`, CI `[36298.5, 37079.1]`) · `2.810 TF/s` | **`1.471x`** | **`1.286x`** | `-0.9%` (`37036.1→36674.3`) |
| `ffn_down` (`12288→4096`, `×32`) | `25793.8 us` (sd `394.1`, CI `[25353.7, 26180.9]`) · `3.996 TF/s` | `30253.5 us` (sd `299.8`, CI `[29363.9, 30853.6]`) · `3.407 TF/s` | `37010.5 us` (sd `533.9`, CI `[36450.3, 37571.0]`) · `2.785 TF/s` | **`1.434x`** | **`1.223x`** | `-17.9%` (`45108.4→37010.5`) |
| `qkv_and_q_proj` (`4096→8192`, `×32`) | `16614.4 us` (sd `160.7`, CI `[16391.0, 16728.5]`) · `4.136 TF/s` | `19018.1 us` (sd `157.4`, CI `[18538.3, 19320.3]`) · `3.613 TF/s` | `24449.9 us` (sd `297.2`, CI `[24194.8, 24818.7]`) · `2.810 TF/s` | **`1.471x`** | **`1.285x`** | `-33.6%` (`36865.8→24449.9`) |
| `hidden_square` (`4096→4096`, `×56`) | `8350.9 us` (sd `150.2`, CI `[8194.5, 8509.8]`) · `4.114 TF/s` | `9561.4 us` (sd `84.3`, CI `[9397.7, 9816.6]`) · `3.593 TF/s` | `12207.3 us` (sd `151.4`, CI `[12062.5, 12380.4]`) · `2.814 TF/s` | **`1.461x`** | **`1.276x`** | `-48.2%` (`23607.0→12207.3`) |
| `full_attn_kv` (`4096→1024`, `×16`) | `2121.0 us` (sd `23.3`, CI `[2090.6, 2139.7]`) · `4.049 TF/s` | `2446.3 us` (sd `101.4`, CI `[2252.2, 2756.5]`) · `3.511 TF/s` | `3059.6 us` (sd `16.8`, CI `[3038.5, 3073.9]`) · `2.807 TF/s` | **`1.442x`** | **`1.250x`** | `-29.1%` (`4319.5→3059.6`) |
| `linear_attn_ab` (`4096→32`, `×48`) | `201.9 us` (sd `2.2`, CI `[199.7, 204.4]`) · `1.328 TF/s` | `241.6 us` (sd `0.8`, CI `[239.2, 243.5]`) · `1.110 TF/s` | `130.0 us` (sd `11.6`, CI `[123.0, 147.4]`) · `2.064 TF/s` | **`0.643x`** | **`0.538x`** | `-54.0%` (`283.2→130.0`) |
| **Weighted 32-Layer Total (`248` ops)** | **`3463.76 ms`** · `4.090 TF/s` (`77.18%` MFU) | **`3987.57 ms`** · `3.553 TF/s` (`67.04%` MFU) | **`5052.70 ms`** · `2.804 TF/s` (`52.91%` MFU) | **`1.458x`** | **`1.267x`** | `-21.0%` (`6398.19→5052.70 ms`) |

#### New `M = 1024` Per-Shape Trial Spread (Min, Max, and Every Trial in `us`)

| Projection Shape | Runtime | Median (`us`) | SD (`us`) | Student-t 95% CI (`us`) | Min (`us`) | Max (`us`) | Spread (`us`) | Trials (`us`) |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `ffn_gate_up` | `MLX 4-bit g64` | `36674.3` | `371.9` | `[36298.5, 37079.1]` | `36185.7` | `37180.9` | `995.1` | `[36612.3, 36736.2, 36402.7, 37015.0, 36185.7, 37180.9]` |
| `ffn_gate_up` | `llama.cpp Q4_0` | `24928.2` | `334.7` | `[24552.3, 25254.9]` | `24544.9` | `25421.2` | `876.3` | `[24544.9, 24545.2, 25004.2, 25053.9, 24852.3, 25421.2]` |
| `ffn_gate_up` | `llama.cpp Q4_K` | `28510.9` | `237.6` | `[27800.9, 28981.6]` | `28117.6` | `28545.3` | `427.7` | `[28117.6, 28545.3, 28510.9]` |
| `ffn_down` | `MLX 4-bit g64` | `37010.5` | `533.9` | `[36450.3, 37571.0]` | `36423.1` | `37710.7` | `1287.5` | `[36423.1, 37219.7, 36801.3, 37452.8, 36456.4, 37710.7]` |
| `ffn_down` | `llama.cpp Q4_0` | `25793.8` | `394.1` | `[25353.7, 26180.9]` | `25353.6` | `26440.1` | `1086.5` | `[25353.6, 25388.0, 26440.1, 25755.5, 25832.1, 25834.3]` |
| `ffn_down` | `llama.cpp Q4_K` | `30253.5` | `299.8` | `[29363.9, 30853.6]` | `29764.0` | `30308.7` | `544.7` | `[29764.0, 30253.5, 30308.7]` |
| `qkv_and_q_proj` | `MLX 4-bit g64` | `24449.9` | `297.2` | `[24194.8, 24818.7]` | `24135.3` | `24900.9` | `765.5` | `[24371.5, 24528.3, 24301.8, 24802.9, 24135.3, 24900.9]` |
| `qkv_and_q_proj` | `llama.cpp Q4_0` | `16614.4` | `160.7` | `[16391.0, 16728.5]` | `16358.9` | `16735.3` | `376.3` | `[16358.9, 16362.6, 16673.1, 16629.1, 16735.3, 16599.6]` |
| `qkv_and_q_proj` | `llama.cpp Q4_K` | `19018.1` | `157.4` | `[18538.3, 19320.3]` | `18747.6` | `19022.3` | `274.7` | `[18747.6, 19022.3, 19018.1]` |
| `hidden_square` | `MLX 4-bit g64` | `12207.3` | `151.4` | `[12062.5, 12380.4]` | `12037.8` | `12399.5` | `361.7` | `[12153.2, 12261.5, 12092.8, 12399.5, 12037.8, 12384.1]` |
| `hidden_square` | `llama.cpp Q4_0` | `8350.9` | `150.2` | `[8194.5, 8509.8]` | `8197.8` | `8604.0` | `406.2` | `[8197.8, 8202.2, 8407.1, 8343.5, 8604.0, 8358.3]` |
| `hidden_square` | `llama.cpp Q4_K` | `9561.4` | `84.3` | `[9397.7, 9816.6]` | `9555.6` | `9704.5` | `148.8` | `[9704.5, 9555.6, 9561.4]` |
| `full_attn_kv` | `MLX 4-bit g64` | `3059.6` | `16.8` | `[3038.5, 3073.9]` | `3033.5` | `3080.4` | `46.8` | `[3056.7, 3040.9, 3080.4, 3063.0, 3033.5, 3062.6]` |
| `full_attn_kv` | `llama.cpp Q4_0` | `2121.0` | `23.3` | `[2090.6, 2139.7]` | `2087.4` | `2146.3` | `58.9` | `[2087.4, 2087.5, 2146.3, 2122.7, 2119.3, 2127.6]` |
| `full_attn_kv` | `llama.cpp Q4_K` | `2446.3` | `101.4` | `[2252.2, 2756.5]` | `2445.2` | `2621.6` | `176.3` | `[2621.6, 2445.2, 2446.3]` |
| `linear_attn_ab` | `MLX 4-bit g64` | `130.0` | `11.6` | `[123.0, 147.4]` | `125.7` | `151.8` | `26.1` | `[131.4, 125.7, 151.8, 128.6, 148.0, 125.7]` |
| `linear_attn_ab` | `llama.cpp Q4_0` | `201.9` | `2.2` | `[199.7, 204.4]` | `198.5` | `205.1` | `6.6` | `[198.5, 202.3, 205.1, 201.6, 203.4, 201.3]` |
| `linear_attn_ab` | `llama.cpp Q4_K` | `241.6` | `0.8` | `[239.2, 243.5]` | `240.4` | `242.1` | `1.6` | `[242.1, 241.6, 240.4]` |

**Comparison with Old `M = 1024`:** Eliminating inter-trial subprocess pauses and single-dispatch GPU P-state dropoff reduces MLX `hidden_square` median from `23607.0 us` (sd `5186.9`) to **`12207.3 us`** (sd `151.4`, `-48.2%`), `qkv_and_q_proj` from `36865.8 us` to **`24449.9 us`** (`-33.6%`), `ffn_down` from `45108.4 us` to **`37010.5 us`** (`-17.9%`), `full_attn_kv` from `4319.5 us` to **`3059.6 us`** (`-29.1%`), and `linear_attn_ab` from `283.2 us` to **`130.0 us`** (`-54.0%`). All five compute-bound MLX shapes now converge cleanly to **`2.785–2.814 TFLOP/s`** (`52.91%` weighted MFU across 32 layers — matching `M = 8192`'s `52.94%` MFU), bringing the true per-op `MLX / Q4_0` ratio at `M = 1024` to **`1.458x`** (vs inflated `1.872x` in the drifted run) and `MLX / Q4_K` to **`1.267x`** (consistent with the end-to-end 1k prefill ratios of `1.375x` / `1.184x`).

### Token Count `M = 8192`

| Projection Shape (`K → N`, ops/model) | `llama.cpp Q4_0` (`us/op` / `TFLOP/s` / `GB/s`) | `llama.cpp Q4_K` (`us/op` / `TFLOP/s` / `GB/s`) | `MLX 4-bit g64` (`us/op`, 95% CI / `TFLOP/s` / `GB/s`) | Ratio (`MLX us / Q4_0 us`) | Ratio (`MLX us / Q4_K us`) |
| --- | --- | --- | --- | ---: | ---: |
| `ffn_gate_up` (`4096→12288`, `×64`) | `197401.0 us` (sd `23.3`) · `4.177 TF/s` · `2.86 GB/s` | `228072.9 us` (sd `148.0`) · `3.615 TF/s` · `2.47 GB/s` | `291722.2 us` (`[289961.2, 293347.8]`) · `2.826 TF/s` · `1.01 GB/s` | **`1.477x`** | **`1.279x`** |
| `ffn_down` (`12288→4096`, `×32`) | `310901.9 us` (sd `135.9`) · `2.652 TF/s` · `1.81 GB/s` | `343749.0 us` (sd `260.1`) · `2.398 TF/s` · `1.64 GB/s` | `291494.1 us` (`[289096.5, 293965.7]`) · `2.828 TF/s` · `1.01 GB/s` | **`0.937x`** | **`0.847x`** |
| `qkv_and_q_proj` (`4096→8192`, `×32`) | `131620.3 us` (sd `24.6`) · `4.176 TF/s` · `3.20 GB/s` | `152424.7 us` (sd `2701.8`) · `3.606 TF/s` · `2.76 GB/s` | `192376.5 us` (`[192215.5, 192451.0]`) · `2.857 TF/s` · `1.14 GB/s` | **`1.461x`** | **`1.262x`** |
| `hidden_square` (`4096→4096`, `×56`) | `65816.0 us` (sd `12.1`) · `4.176 TF/s` · `4.22 GB/s` | `77733.3 us` (sd `1098.6`) · `3.536 TF/s` · `3.57 GB/s` | `100090.9 us` (`[97229.5, 102660.0]`) · `2.746 TF/s` · `1.43 GB/s` | **`1.520x`** | **`1.287x`** |
| `full_attn_kv` (`4096→1024`, `×16`) | `16449.2 us` (sd `3.8`) · `4.177 TF/s` · `10.34 GB/s` | `18987.8 us` (sd `34.3`) · `3.619 TF/s` · `8.96 GB/s` | `34691.0 us` (`[26754.6, 39804.3]`) · `1.980 TF/s` · `2.48 GB/s` | **`2.108x`** | **`1.827x`** |
| `linear_attn_ab` (`4096→32`, `×48`) | `1097.3 us` (sd `0.7`) · `1.957 TF/s` · `123.33 GB/s` | `1236.1 us` (sd `1.2`) · `1.737 TF/s` · `109.48 GB/s` | `1624.4 us` (`[1009.2, 2075.6]`) · `1.321 TF/s` · `41.67 GB/s` | **`1.480x`** | **`1.314x`** |
| **Weighted 32-Layer Total (`248` ops)** | **`30795.93 ms`** · `3.680 TF/s` (`69.44%` MFU) | **`35190.43 ms`** · `3.221 TF/s` (`60.77%` MFU) | **`40392.21 ms`** · `2.806 TF/s` (`52.94%` MFU) | **`1.311x`** | **`1.147x`** |

### `llama-cli` Q4_0 Prompt-Eval Perf Probe (`pp1020`, `-fa on`)

```text
[ Prompt: 270.3 t/s | Generation: 0.0 t/s ]
```

