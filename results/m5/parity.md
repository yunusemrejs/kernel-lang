# M5 End-to-End Parity Verification (`results/m5/parity.md`)

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

- **Overall Parity Verdict:** **`PASS`**
- **Model:** `models/qwen3.5-9b-mlx-4bit` (`mlx==0.33.0`, `mlx-lm==0.32.2`)
- **Git Commit (base):** `edc5f6b8345f9ce65ed536ca61d9bff5b75455b6`
- **Kernel Configs:** `half=64x64x32_sg2x2_sw4_vw2_pf1_half`, `float=64x64x32_sg2x2_sw4_vw2_pf1_float`
- **FP32-Staged Layer Overrides (`tg_dtype="float"`):** `24` (`language_model.model.layers.0.linear_attn.in_proj_b`, `language_model.model.layers.1.linear_attn.in_proj_b`, `language_model.model.layers.10.linear_attn.in_proj_b`, `language_model.model.layers.12.linear_attn.in_proj_b`, `language_model.model.layers.13.linear_attn.in_proj_b`, `language_model.model.layers.14.linear_attn.in_proj_b`, `language_model.model.layers.16.linear_attn.in_proj_b`, `language_model.model.layers.17.linear_attn.in_proj_b`, `language_model.model.layers.18.linear_attn.in_proj_b`, `language_model.model.layers.2.linear_attn.in_proj_b`, `language_model.model.layers.20.linear_attn.in_proj_b`, `language_model.model.layers.21.linear_attn.in_proj_b`, `language_model.model.layers.22.linear_attn.in_proj_b`, `language_model.model.layers.24.linear_attn.in_proj_b`, `language_model.model.layers.25.linear_attn.in_proj_b`, `language_model.model.layers.26.linear_attn.in_proj_b`, `language_model.model.layers.28.linear_attn.in_proj_b`, `language_model.model.layers.29.linear_attn.in_proj_b`, `language_model.model.layers.30.linear_attn.in_proj_b`, `language_model.model.layers.4.linear_attn.in_proj_b`, `language_model.model.layers.5.linear_attn.in_proj_b`, `language_model.model.layers.6.linear_attn.in_proj_b`, `language_model.model.layers.8.linear_attn.in_proj_b`, `language_model.model.layers.9.linear_attn.in_proj_b`)
- **System Telemetry:** thermal `nominal` -> `nominal`, mem free `73.0%` -> `27.0%`, swap `8434.44` -> `9867.44 MB` (delta `+1433.00 MB`, flagged=`True`)

## 1. Greedy 64-Token Parity & First-Step Logit Diffs (`temp=0.0`)

| Prompt | Prompt Len | Greedy 64/64 Match | First-Step `max_abs` | First-Step `mean_abs` | Top-1 Match | Cosine Sim | Prefill Patched Calls (half/float) | Decode (`M=1`) Patched / Stock Calls |
| --- | ---: | :---: | ---: | ---: | :---: | ---: | :---: | :---: |
| `short` | `64` | **`64/64`** (PASS) | `0.093750` | `0.013498` | `True` | `0.99998396` | `225/24` | `0/15687` |
| `1k` | `1024` | **`64/64`** (PASS) | `0.093750` | `0.014477` | `True` | `0.99997692` | `450/48` | `0/15687` |
| `8k` | `8192` | **`64/64`** (PASS) | `0.093750` | `0.010991` | `True` | `0.99998029` | `3600/384` | `0/15687` |

## 2. Exact 8k (8192-Token) Cross-Entropy Perplexity

- **Corpus:** deterministic 8192-token slice from committed repo docs (`README.md`, `results/m0/target.md`, `results/m0/reprofile.md`, `results/m1/summary.md`, `results/m3/summary.md`, `results/m4/summary.md`, `results/m5/summary.md`)
- **Predictions Evaluated:** `8191` tokens (`chunk_size=512`)

| Stack | Mean NLL (nats/tok) | Perplexity | Abs Diff vs Stock | Rel Diff vs Stock (%) |
| --- | ---: | ---: | ---: | ---: |
| Stock `mlx-lm 0.32.2` | `1.46246293` | `4.316578` | `0.000000` | `0.0000%` |
| Patched `kernel-lang` QMM | `1.45847980` | `4.299419` | `0.017159` | `-0.397520%` |

## 3. Decode (`M == 1`) Stock Routing Proof & Step 2 Diagnosis

- **Decode (`M == 1`) Stock Routing:** Across all 3 prompts, `M == 1` autoregressive decode calls recorded **`0` patched kernel-lang calls** and **`15,687` (`100%`) stock `mx.quantized_matmul` calls**, confirming zero intrusion on decode.
- **FP32-Staging Diagnosis (`24` `in_proj_b` layers = `0.045%` of prefill FLOPs):** On the initial all-`half` pass (`fp32_layers=[]`), `short` and `8k` matched `64/64` while `1k` flipped at token 54 (a 1-`bf16`-ULP `0.125` top-1/top-2 margin). Bisection isolated the 24 GatedDeltaNet recurrent update-gate projections (`linear_attn.in_proj_b`, shape `N=32, K=4096`, `0.045%` of total prefill FLOPs); routing those 24 layers to `tg_dtype="float"` achieved `64/64` exact greedy parity across all 3 prompts (`short`, `1k`, `8k`) while keeping `225/249` layers (`99.95%` of prefill FLOPs) on the exact winning `64x64x32_sg2x2_sw4_vw2_pf1_half` kernel from commit `edc5f6b`.
- **8k Perplexity Note (`4.2994` vs `4.3166`, `-0.3975%`):** Stock MLX `bf16` `mx.quantized_matmul` rounds dequantized 4-bit weights `q * scale + bias` to 7-bit `bf16` prior to MMA, whereas `kernel-lang`'s FP16/FP32 threadgroup staging preserves 10–23 mantissa bits during dequantization with FP32 `simdgroup_float8x8` accumulation, resulting in slightly lower (better) cross-entropy perplexity on the 8,192-token slice.
