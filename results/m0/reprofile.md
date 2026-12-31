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

### Token Count `M = 1024`

| Projection Shape (`K → N`, ops/model) | `llama.cpp Q4_0` (`us/op` / `TFLOP/s` / `GB/s`) | `llama.cpp Q4_K` (`us/op` / `TFLOP/s` / `GB/s`) | `MLX 4-bit g64` (`us/op`, 95% CI / `TFLOP/s` / `GB/s`) | Ratio (`MLX us / Q4_0 us`) | Ratio (`MLX us / Q4_K us`) |
| --- | --- | --- | --- | ---: | ---: |
| `ffn_gate_up` (`4096→12288`, `×64`) | `24609.8 us` (sd `10.9`) · `4.188 TF/s` · `3.87 GB/s` | `28177.4 us` (sd `6.8`) · `3.658 TF/s` · `3.38 GB/s` | `37036.1 us` (`[36713.6, 37139.9]`) · `2.783 TF/s` · `1.67 GB/s` | **`1.504x`** | **`1.314x`** |
| `ffn_down` (`12288→4096`, `×32`) | `25509.9 us` (sd `42.2`) · `4.040 TF/s` · `3.74 GB/s` | `29844.0 us` (sd `277.5`) · `3.453 TF/s` · `3.19 GB/s` | `45108.4 us` (`[37288.9, 48458.0]`) · `2.285 TF/s` · `1.37 GB/s` | **`1.768x`** | **`1.511x`** |
| `qkv_and_q_proj` (`4096→8192`, `×32`) | `16373.7 us` (sd `4.6`) · `4.196 TF/s` · `4.22 GB/s` | `18779.6 us` (sd `8.8`) · `3.659 TF/s` · `3.68 GB/s` | `36865.8 us` (`[27595.8, 41559.8]`) · `1.864 TF/s` · `1.19 GB/s` | **`2.251x`** | **`1.963x`** |
| `hidden_square` (`4096→4096`, `×56`) | `8203.3 us` (sd `3.2`) · `4.188 TF/s` · `5.24 GB/s` | `9400.8 us` (sd `3.4`) · `3.654 TF/s` · `4.57 GB/s` | `23607.0 us` (`[14829.1, 27709.9]`) · `1.455 TF/s` · `1.11 GB/s` | **`2.877x`** | **`2.511x`** |
| `full_attn_kv` (`4096→1024`, `×16`) | `2086.8 us` (sd `1.2`) · `4.116 TF/s` · `11.17 GB/s` | `2397.1 us` (sd `0.9`) · `3.583 TF/s` · `9.73 GB/s` | `4319.5 us` (`[3383.3, 4815.9]`) · `1.988 TF/s` · `2.97 GB/s` | **`2.069x`** | **`1.801x`** |
| `linear_attn_ab` (`4096→32`, `×48`) | `200.5 us` (sd `1.6`) · `1.338 TF/s` · `84.68 GB/s` | `235.7 us` (sd `0.8`) · `1.138 TF/s` · `72.02 GB/s` | `283.2 us` (`[202.8, 358.2]`) · `0.947 TF/s` · `30.10 GB/s` | **`1.412x`** | **`1.201x`** |
| **Weighted 32-Layer Total (`248` ops)** | **`3417.71 ms`** · `4.145 TF/s` (`78.22%` MFU) | **`3935.43 ms`** · `3.600 TF/s` (`67.93%` MFU) | **`6398.19 ms`** · `2.214 TF/s` (`41.78%` MFU) | **`1.872x`** | **`1.625x`** |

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

