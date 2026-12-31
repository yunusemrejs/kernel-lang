# M0 Target Model Selection & Apple M1 Pro Profiling (`Qwen3.5-9B`)

> **Thermal Gating Disclosure:** Thermal gating: `ProcessInfo.thermalState` only; GPU-frequency gating via `powermetrics` is unavailable (no passwordless sudo).
>
> **Timing Methodology Note:** All throughput numbers below are measured with each runtime's own native timing harness (`llama-bench` JSON output for `llama.cpp` Metal; synchronized Python `mlx_lm` timing with prompt caching OFF for `mlx-lm`), **not** the external HTTP/client harness planned for M5. Raw machine-readable evidence lives in [`results/m0/target_profile.json`](./target_profile.json).

---

## 1. Model Shortlist (Live Hugging Face API Evidence, 2026-12-31)

| Model | Decision | GGUF Artifact (`Q4_K_M`) | MLX 4-bit Artifact | Combined Size | 16 GB Unified RAM Fit Verdict |
| --- | --- | --- | --- | --- | --- |
| **Qwen3.5-9B** | **CHOSEN** | [`unsloth/Qwen3.5-9B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) — `Qwen3.5-9B-Q4_K_M.gguf` (`5.68 GB` / `5,680,522,464 B`, `4,873,639` downloads) | [`lmstudio-community/Qwen3.5-9B-MLX-4bit`](https://huggingface.co/lmstudio-community/Qwen3.5-9B-MLX-4bit) (`5.98 GB` repo / `5.9502 GB` safetensors / `5.0380 GB` text weights, `437,490` downloads) | `11.66 GB` | **Fits comfortably** (~`5.0–5.7 GB` text weights; measured MLX peak `5.5156–5.9380 GiB` at 1k–8k context) with hybrid GatedDeltaNet + GQA architecture (`32` layers = `24` linear_attention + `8` full_attention). |
| **Ornith-1.5-9B** | Runner-up | [`ornith-ai/Ornith-1.5-9B-GGUF`](https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF) — `Ornith-1.5-9B-Q4_K_M.gguf` (`5.78 GB`, `5,819,623` downloads) | [`ornith-ai/Ornith-1.5-9B-MLX-4bit`](https://huggingface.co/ornith-ai/Ornith-1.5-9B-MLX-4bit) (`5.06 GB`, `245,957` downloads) | `10.84 GB` | Fits 16 GB RAM, but lower MLX adoption and narrower hybrid-op coverage than Qwen3.5-9B. |
| **gemma-4-12b-it** | Not chosen | [`unsloth/gemma-4-12b-it-GGUF`](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF) — `gemma-4-12b-it-Q4_K_M.gguf` (`7.12 GB`, `2,559,141` downloads) | [`lmstudio-community/gemma-4-12B-it-MLX-4bit`](https://huggingface.co/lmstudio-community/gemma-4-12B-it-MLX-4bit) (`6.77 GB`, `323,422` downloads) | `13.89 GB` | ~`7 GB` weights leaves tighter KV-cache headroom on 16 GB RAM alongside host OS/background apps. |
| **Inkling-2-Mini** | **REJECTED** | [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) — `Inkling-2-Mini-UD-Q4_K_M.gguf` (`16.61 GB`, `8,976,993` downloads) | [`lmstudio-community/Inkling-2-Mini-MLX-4bit`](https://huggingface.co/lmstudio-community/Inkling-2-Mini-MLX-4bit) (`17.29 GB`, `1,305,368` downloads) | `33.90 GB` | **Rejected — too large for 16 GB unified memory** (weights alone exceed 16 GB RAM). |

### Verified `Qwen3.5-9B` Architecture (`models/qwen3.5-9b-mlx-4bit/config.json`)
- `Qwen3_5ForConditionalGeneration` (`32` text layers, `full_attention_interval = 4`): **`24` `linear_attention` (GatedDeltaNet)** layers + **`8` `full_attention` (GQA + output gate)** layers.
- `hidden_size = 4096`, `intermediate_size = 12288`, `vocab_size = 248320`, `dtype = bfloat16`, `mamba_ssm_dtype = float32`.
- Full attention: `16` Q heads, `4` KV heads, `head_dim = 256`, `partial_rotary_factor = 0.25`.
- Linear attention: `16` K heads, `32` V heads, `head_k_dim = 128`, `head_v_dim = 128`, `conv_kernel_dim = 4`.
- Note on `llama.cpp` binary: Homebrew `/opt/homebrew/bin/llama-bench` (build `9190 b64739ea3`, linked against Homebrew `libggml-base.0.27.0.dylib`) aborted on Qwen3.5-9B with `src/ggml.c:6421: GGML_ASSERT(state->ne[0] == S_v) failed` inside `ggml_gated_delta_net` during `qwen35` `graph_reserve`. All `llama.cpp` measurements below were executed using a clean source build of `ggml-org/llama.cpp` commit `6ea86e84164929ef675bc0dbbfaef131f9117427` (`-DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release`) built inside gitignored `tmp/llama.cpp/build_clt` (`-fa 1`, `r=3`).

---

## 2. Runtime Comparison on Apple M1 Pro (`llama.cpp` Metal vs `mlx-lm`)

Hardware ceiling: Apple M1 Pro (`MacBookPro18,1`), 16-core Apple7 GPU, `B_peak = 200 GB/s` DRAM bandwidth, `F_peak = 5.3 TFLOP/s` FP16/BF16, 16 GB unified memory.

| Regime | `llama.cpp` Metal (`6ea86e8`, `Q4_K_M`, `5.0656 bpw`, `5.6805 GB` file / `5.6695 GB` tensor data) | `mlx-lm` `0.32.2` (`4-bit affine g=64`, `4.5014 bpw` text / `4.50` theoretical, `5.9502 GB` safetensors / `5.0380 GB` text) | Latency Ratio (`mlx / llama`) | Faster Runtime |
| --- | --- | --- | --- | --- |
| **Prefill 1k (`pp1024`)** | `237.370` tok/s (med `237.368`, sd `0.009`) · `4.2128 ms/tok` · `0.1317 ms/layer` | `157.270` tok/s (med `148.729`, sd `19.645`) · `6.3585 ms/tok` · `0.1987 ms/layer` | `1.509x` slower (mean) | **`llama.cpp` Metal** (`1.51x`) |
| **Prefill 8k (`pp8192`)** | `200.907` tok/s (med `194.907`, sd `23.455`) · `4.9774 ms/tok` · `0.1555 ms/layer` | `120.698` tok/s (med `142.900`, sd `42.443`*) · `8.2851 ms/tok` · `0.2589 ms/layer` | `1.665x` slower (mean) / `1.364x` (med) | **`llama.cpp` Metal** (`1.36–1.66x`) |
| **Decode depth 0 (`tg128`, `d=0`)** | `19.591` tok/s (med `20.341`, sd `1.722`) · `51.0437 ms/tok` · `1.5951 ms/layer` · `55.54%` BFU | *(not separately run; see matched depth 1k/8k)* | — | — |
| **Decode depth 1k (`tg128`, `d=1024`)** | `18.727` tok/s (med `19.079`, sd `1.477`) · `53.4001 ms/tok` · `1.6688 ms/layer` · `53.09%` BFU | `29.214` tok/s (med `28.689`, sd `1.202`) · `34.2300 ms/tok` · `1.0697 ms/layer` · `73.59%` BFU | `0.641x` (`1.56x` faster) | **`mlx-lm`** (`1.56x`) |
| **Decode depth 8k (`tg128`, `d=8192`)** | `16.660` tok/s (med `16.849`, sd `1.120`) · `60.0232 ms/tok` · `1.8757 ms/layer` · `47.23%` BFU | `20.825` tok/s (med `25.773`, sd `8.594`*) · `48.0193 ms/tok` · `1.5006 ms/layer` · `52.46%` BFU | `0.800x` mean / `0.654x` med | **`mlx-lm`** (`1.25–1.53x`) |

*\*Note on `mlx-lm` 8k repeat 2:* Repeat 2 experienced a transient host swap/thermal dip (`71.76 tok/s` pp, `10.90 tok/s` tg), whereas clean repeats 1 and 3 measured `142.90 / 147.435 tok/s` prefill and `25.801 / 25.773 tok/s` decode (`peak = 5.89–5.94 GiB`). Both mean and median are shown so neither runtime is overstated.

### Runtime Telemetry, Thermal State, Swap Flags & Heavy Processes

| Run | Thermal (Before → After) | Mem Free % (Before → After) | Swap Used MB (Before → After) | Swap Delta MB | Swap Grew Flag | Peak MLX Mem | Top Heavy Processes (RSS Snapshot) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `llama.cpp` Run 1 (`pp1k,8k` + `tg0`) | `nominal` → `fair` | `76%` → `57%` | `6038.06` → `10101.88` | `+4063.82` | **FLAGGED (`True`)** | n/a | `language_server` (`1507.8 MB`), `Antigravity Helper` (`569.5 MB`), `mds_stores` (`300.1 MB`), `Chrome Helper` (`292.4 MB`) |
| `llama.cpp` Run 2 (`tg1k,8k` `-d`) | `fair` → `fair` | `57%` → `64%` | `10085.88` → `14529.81` | `+4443.93` | **FLAGGED (`True`)** | n/a | `python` (`1965.1 MB`), `Unity` (`303.3 MB`), `Grok Bot Helper` (`186.1 MB`), `Chrome` (`81.0 MB`) |
| `mlx-lm` `ctx_1k` (`pp1k` + `tg1k`) | `fair` → `fair` | `27%` → `32%` | `8800.44` → `9328.25` | `+527.81` | **FLAGGED (`True`)** | `5.5156 GiB` | `language_server` / `Grok Bot` / `Antigravity` / `Chrome` |
| `mlx-lm` `ctx_8k` (`pp8k` + `tg8k`) | `fair` → `fair` | `32%` → `18%` | `9308.31` → `11876.75` | `+2568.44` | **FLAGGED (`True`)** | `5.9380 GiB` | `language_server` / `Grok Bot` / `Antigravity` / `Chrome` |
| `profile_ops` `prefill_1k` | `fair` → `fair` | `39%` → `40%` | `11316.38` → `8893.50` | `-2422.88` | `False` | — | `language_server` (`967.0 MB`), `Grok Bot Helper` (`655.4 MB`), `Antigravity` (`606.0 MB`) |
| `profile_ops` `prefill_8k` | `fair` → `nominal` | `40%` → `59%` | `8877.50` → `10384.31` | `+1506.81` | **FLAGGED (`True`)** | — | `language_server` (`967.0 MB`), `Grok Bot Helper` (`655.4 MB`), `Antigravity` (`606.0 MB`) |
| `profile_ops` `decode_1k` | `nominal` → `nominal` | `59%` → `58%` | `10384.31` → `10368.31` | `-16.00` | `False` | — | `language_server` (`979.1 MB`), `Grok Bot Helper` (`655.8 MB`), `Antigravity` (`606.0 MB`) |
| `profile_ops` `decode_8k` | `nominal` → `nominal` | `58%` → `58%` | `10368.31` → `10352.31` | `-16.00` | `False` | — | `language_server` (`979.5 MB`), `Grok Bot Helper` (`655.9 MB`), `Antigravity` (`606.0 MB`) |

---

## 3. Per-Op Metal Profile on Apple M1 Pro (`mlx-lm` Real Submodules)

Weighted across all `32` layers (`24` linear_attention + `8` full_attention) plus final norm and `lm_head` (1-token logits). Reconciliation ratios (`sum_ops / full_layers`): `1.0660` (`prefill_1k`), `1.0113` (`prefill_8k`), `0.9990` (`decode_1k`), `0.9559` (`decode_8k`).

| Op Category | `prefill_1k` (`ms` / `%`) | `prefill_8k` (`ms` / `%`) | `decode_1k` (`ms` / `%`) | `decode_8k` (`ms` / `%`) | M1 Pro Roofline (`BFU` / `MFU` on `lin` & `fa` layers) |
| --- | --- | --- | --- | --- | --- |
| **`quantized_matmul` (4-bit affine `g=64`)** | **`5361.822 ms` (`94.12%`)** | **`41151.363 ms` (`90.93%`)** | **`27.770 ms` (`82.75%`)** | **`26.443 ms` (`74.40%`)** | Prefill: **`49.46%`–`52.03% MFU`** (`2.62–2.76 TFLOP/s` compute-bound); Decode: **`80.53%`–`85.54% BFU`** (`161.1–171.1 GB/s` memory-bound) |
| `linear_attention_recurrence` (GatedDeltaNet) | `227.986 ms` (`4.00%`) | `1976.882 ms` (`4.37%`) | `2.530 ms` (`7.54%`) | `2.167 ms` (`6.10%`) | `9.50 ms/L` (1k pp), `82.37 ms/L` (8k pp), `0.09–0.11 ms/L` (decode) |
| `full_attention_sdpa` (RoPE + KV + SDPA) | `63.122 ms` (`1.11%`) | `1743.022 ms` (`3.85%`) | `1.677 ms` (`5.00%`) | `5.452 ms` (`15.34%`) | Prefill: `20.66%` (1k) / `47.64%` (8k) MFU; Decode 8k: `0.6815 ms/L` |
| `rms_norm` | `7.741 ms` (`0.14%`) | `69.070 ms` (`0.15%`) | `0.731 ms` (`2.18%`) | `0.627 ms` (`1.76%`) | Sub-2.2% share across all regimes |
| `swiglu_activation` | `25.254 ms` (`0.44%`) | `193.386 ms` (`0.43%`) | `0.400 ms` (`1.19%`) | `0.459 ms` (`1.29%`) | Sub-1.3% share across all regimes |
| `residual_add` | `11.111 ms` (`0.20%`) | `120.936 ms` (`0.27%`) | `0.451 ms` (`1.34%`) | `0.392 ms` (`1.10%`) | Sub-1.4% share across all regimes |
| **Total (full layers measured)** | **`5344.496 ms`** | **`44747.419 ms`** | **`33.591 ms`** | **`37.181 ms`** | Matches end-to-end `mlx-lm` `decode_1k` (`34.23 ms/tok`) cleanly |

---

## 4. Chosen Op + Runtime & Frozen Codegen ABI Decision

- **Chosen Runtime (`codegen_abi.frozen_target` in `lang/contract/v0.2.json`):** **`mlx_metal_kernel`** (`mlx-lm` / MLX Metal body-only MSL via `mx.fast.metal_kernel`).
- **Chosen Op:** **4-bit affine `quantized_matmul` prefill GEMM (`bits=4, group_size=64, bf16`)**.

### Concrete Engineering Rationale (Measured on M1 Pro)
1. **Real measured gap in a single dominant op:** `mlx-lm` trails `llama.cpp` Metal on prefill by **`1.509x` at 1k** (`157.27` vs `237.37 tok/s`) and **`1.364x` median / `1.665x` mean at 8k** (`142.90`/`120.70` vs `194.91`/`200.91 tok/s`). Per-op profiling proves that **`quantized_matmul` alone accounts for `94.12%` of 1k prefill and `90.93%` of 8k prefill**, while achieving only **`49.46%`–`52.03%` MFU** (`2.62–2.76 TFLOP/s` out of `5.3 TFLOP/s` peak, versus our M0 dense FP16 GEMM baseline at `83.2% MFU` = `4.41 TFLOP/s` and `llama.cpp` `Q4_K_M` Metal prefill at `237.37 tok/s` ≈ `72.6%` effective MFU).
2. **Pre-measurement hypothesis cleanly falsified:** Prior to measuring, `linear_attention_recurrence` (GatedDeltaNet) was suspected as the MLX prefill bottleneck; real M1 Pro profiling showed it is only **`4.00%` (1k) / `4.37%` (8k)** of prefill time (Amdahl speedup ceiling `< 1.05x`), whereas `quantized_matmul` has a `> 10x` Amdahl ceiling (`91–94%` share) and a proven **`~1.5x`** gap against `llama.cpp` on this exact chip.
3. **Why freeze to `mlx_metal_kernel` rather than `ggml_metal_shim`:**
   - `mlx-lm` ALREADY leads `llama.cpp` Metal on decode by **`1.56x` at 1k** (`29.21` vs `18.73 tok/s`) and **`1.53x` median at 8k** (`25.77` vs `16.85 tok/s`), saturating **`80.5%`–`85.5%` BFU** on decode `quantized_matmul` with lower unified memory footprint (`5.52–5.94 GiB` peak vs `llama.cpp`'s `+8.5 GB` swap surge).
   - Closing the single `quantized_matmul` prefill GEMM gap inside `mlx-lm` via `mx.fast.metal_kernel` fixes `mlx-lm`'s only real deficit while preserving its decode leadership and avoiding brittle C++/dylib ABI coupling (evidenced directly by Homebrew `llama-bench` 9190 aborting on `libggml 0.27.0`).
