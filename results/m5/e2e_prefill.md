# M5 End-to-End Prefill Benchmark (`results/m5/e2e_prefill.md`)

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

- **Model:** `models/qwen3.5-9b-mlx-4bit` (`mlx==0.33.0`, `mlx-lm==0.32.2`)
- **Git Commit (base):** `59fd9ea368255fac880d9f0b63f9561a469043c4`
- **Runtime Monkeypatch:** `kernels/m5/mlx_lm_patch.py` (`M > 1` only; decode `M == 1` stays on stock `mx.quantized_matmul`)
- **Kernel Config:** `64x64x32_sg2x2_sw4_vw2_pf1_half` (`fp32_layers`: `24`)
- **Protocol:** Exact ABBA pairs (`A1 -> B1 -> B2 -> A2`), prompt caching OFF, `prefill_step_size=512`, same 1k/8k prompts as `model/profile_mlxlm.py` and Step 2 parity, exact Student-$t$ 95% CIs, swap-growth gate `>64.0 MB`.

## 1. End-to-End Prefill Throughput (`tok/s`, Higher Is Better)

| Stack | Context | Clean Pairs / Disc. Thermal / Disc. Swap | Median `tok/s` | Mean `tok/s` | 95% CI (`tok/s`) | Speedup vs Stock | Latency Diff (95% CI) | Peak Mem (GiB) | Thermal | Notes |
| --- | :---: | :---: | ---: | ---: | :---: | ---: | :---: | ---: | :---: | --- |
| Stock `mlx-lm 0.32.2` | `1k` (`1024`) | `5 / 0 / 1` | `188.52` | `190.55` | `[184.59, 196.51]` | `1.000x` | `0.00%` | `5.52` | `nominal` | same-run ABBA arm A |
| **Patched `kernel-lang` QMM** | `1k` (`1024`) | `5 / 0 / 1` | **`215.48`** | `217.46` | `[211.41, 223.51]` | **`1.143x`** | **`-12.25%`** `[-13.91%, -10.59%]` | `5.54` | `nominal` | same-run ABBA arm B |
| `llama.cpp Q4_0` (`results/m0/reprofile.json`, `12fa8dc`) | `1k` (`1024`) | `5 / 0 / 0` | `275.74` | `275.75` | `[275.61, 275.89]` | — | — | — | `nominal` | **not same-run** (reference) |
| Stock `mlx-lm 0.32.2` | `8k` (`8192`) | `5 / 0 / 0` | `190.86` | `190.78` | `[190.54, 191.02]` | `1.000x` | `0.00%` | `5.94` | `nominal` | same-run ABBA arm A |
| **Patched `kernel-lang` QMM** | `8k` (`8192`) | `5 / 0 / 0` | **`241.27`** | `241.29` | `[240.95, 241.64]` | **`1.264x`** | **`-20.94%`** `[-21.03%, -20.84%]` | `5.93` | `nominal` | same-run ABBA arm B |
| `llama.cpp Q4_0` (`results/m0/reprofile.json`, `12fa8dc`) | `8k` (`8192`) | `5 / 0 / 0` | `261.32` | `261.38` | `[261.09, 261.67]` | — | — | — | `nominal` | **not same-run** (reference) |

## 2. Decode (`M == 1`) Sanity & Stock Routing Check

- **Depth / Tokens:** `1024` prompt depth, `64` generated tokens x `3` paired runs.
- **Stock `mlx-lm 0.32.2` Decode Median:** `34.59 tok/s` (95% CI `[34.45, 34.70]`)
- **Patched `mlx-lm` Decode Median:** `34.59 tok/s` (95% CI `[34.48, 34.70]`, diff `+0.00%`)
- **M == 1 Routing Proof:** `m1_100pct_stock_routed = True` (`0` kernel-lang calls during decode; `100%` stock `mx.quantized_matmul`).

## 3. Memory Pressure & Swap Usage Telemetry

| Regime | Mem Free (Before -> After) | Swap Used (Before -> After) | Swap Delta (MB) | Swap Flagged (>64 MB) | Thermal Max |
| --- | :---: | :---: | ---: | :---: | :---: |
| `prefill_1k` | `27.0% -> 31.0%` | `6816.44 -> 6829.06 MB` | `+12.62` | `False` | `nominal` |
| `prefill_8k` | `26.0% -> 30.0%` | `6781.06 -> 6669.00 MB` | `-112.06` | `False` | `nominal` |
