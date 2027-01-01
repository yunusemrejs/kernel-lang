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

## 4. Per-Step 64-Token Decode Logit Parity & Natural-Text Prompt Follow-Up

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

### 4.1 Execution Path & Causality

- **Prefill vs Decode Routing:** Prefill uses the patched `kernel-lang` path (`M > 1`, `225` layers on `half` TG staging + the same `24` `linear_attn.in_proj_b` layers on `float` TG staging); decode steps are `M = 1` and use stock `mx.quantized_matmul` (`0` patched calls during decode). Therefore, per-step diffs come from the prefill KV cache/state (and, if a prompt ever diverges in greedy token selection, from the resulting divergent autoregressive inputs fed to each stack on subsequent steps).
- **Model / Runtime:** `models/qwen3.5-9b-mlx-4bit` (`mlx==0.33.0`, `mlx-lm==0.32.2`, git `a61001c241043cdfd23ea8af3024f1e96ab5e040`, `prefill_step_size=512`, `fp32_layers=24`)
- **Raw Per-Step Data:** [`results/m5/parity_steps.json`](./parity_steps.json) (`4 x 64 = 256` step records).

### 4.2 System Telemetry (Before -> After)

- **`ProcessInfo.thermalState`:** `nominal` -> `nominal`
- **`memory_pressure -Q`:** `57.0%` (`normal`, raw: `System-wide memory free percentage: 57%`) -> `38.0%` (`normal`, raw: `System-wide memory free percentage: 38%`)
- **`sysctl vm.swapusage`:** `4519.31 MB` (`vm.swapusage: total = 6144.00M  used = 4519.31M  free = 1624.69M  (encrypted)`) -> `6784.56 MB` (`vm.swapusage: total = 8192.00M  used = 6784.56M  free = 1407.44M  (encrypted)`)
- **Swap Growth:** `+2265.25 MB` (threshold `> 64.0 MB`, flagged=`True`)

### 4.3 Natural-Text Prompt Provenance

- **Source:** `lang/README.md`, 1-based lines `3–3` (`matches_current_repo_file=True`)
- **Token Count:** `208` tokens
- **SHA-256 (UTF-8):** `56023fede5680063bac11d7c22c237d760550e58e67d3352aa09c98e2c3234ea`
- **Exact Verbatim Text:**

> Implements M1–M5 against the frozen Contract `v0.2` (`lang/contract/v0.2.json`, ABI `mlx_metal_kernel`), including rank polymorphism (`[...]`, `[..., N]`, `numel(buf)`, `batch(buf)`), 1D/2D/3D double-buffered threadgroup `shared` memory/tiles, cooperative `for` loops, 2D blocked `simdgroup_matrix` (8x8 MMA) dense GEMM with FP32 accumulation, bitwise operators (`&`, `|`, `^`, `<<`, `>>`, `~`), unsigned integer types (`u32`, `u16`, `u8`), nibble unpack & affine dequant primitives (`unpack_u4`, `unpack_bits`, `dequant_affine`, `tile_dequant_q4`), 4-bit affine quantized matmul (`kernels/m5/qmm_4bit_affine.x`), and autotuning.

### 4.4 bf16 ULP Formula & Low-Margin Criterion

- **Formula:** For finite logit x: let a = |x| (negative logits use magnitude |x| symmetrically, so ulp_bf16(-x) = ulp_bf16(x)). If a == 0 or a < 2^-126 (zero and bf16 subnormal range), ulp_bf16(x) = 2^-133 (~9.18355e-41, smallest positive bf16 subnormal). For normal finite magnitudes a >= 2^-126, ulp_bf16(x) = 2^(floor(log2(a)) - 7), computed bit-exactly via math.frexp/math.ldexp (7 explicit significand bits in bf16). A step is flagged when (top1_logit - top2_logit) < 2 * ulp_bf16(top1_logit) on either stack.
- **Threshold:** Flag any step where `top1_logit - top2_logit < 2 * ulp_bf16(top1_logit)` on **either** stack (stock or patched, each using its own top-1 minus its own top-2).

### 4.5 Per-Prompt 64-Step Summary

| Prompt | Len | Identical Tokens | First Div (0-idx) | Worst `max_abs` (step 0-idx) | Min Cosine Sim (step 0-idx) | Low-Margin Flagged (`< 2 ULP`) | Decode (`M=1`) Patched / Stock |
| --- | ---: | :---: | :---: | ---: | ---: | :---: | :---: |
| `short` | `64` | **`64/64`** (PASS) | none | `1.718750` (`t=58`) | `0.99500609` (`t=58`) | `1` (steps: 21) | `0/15687` |
| `1k` | `1024` | **`64/64`** (PASS) | none | `0.625000` (`t=11`) | `0.99911912` (`t=15`) | `3` (steps: 1, 18, 54) | `0/15687` |
| `8k` | `8192` | **`64/64`** (PASS) | none | `9.375000` (`t=45`) | `0.80694194` (`t=45`) | `1` (steps: 6) | `0/15687` |
| `natural` | `208` | **`64/64`** (PASS) | none | `4.429688` (`t=50`) | `0.98809266` (`t=50`) | `4` (steps: 27, 39, 55, 60) | `0/15687` |

### 4.6 Autoregressive Divergence & Input Trace

- **`short`:** All 64/64 greedy tokens stayed identical; both stacks received identical prompt and autoregressive decode inputs on every step (0..63).
- **`1k`:** All 64/64 greedy tokens stayed identical; both stacks received identical prompt and autoregressive decode inputs on every step (0..63).
- **`8k`:** All 64/64 greedy tokens stayed identical; both stacks received identical prompt and autoregressive decode inputs on every step (0..63).
- **`natural`:** All 64/64 greedy tokens stayed identical; both stacks received identical prompt and autoregressive decode inputs on every step (0..63).

### 4.7 Low-Margin Flagged Steps (`margin < 2 bf16 ULP` on Stock or Patched)

| Prompt | Step (0-idx / 1-idx) | Stock Top-1 Logit | Stock Margin (ULPs) | Stock `<2 ULP` | Patched Top-1 Logit | Patched Margin (ULPs) | Patched `<2 ULP` | `max_abs_diff` | Top-1 Match |
| --- | :---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | :---: |
| `short` | `21` / `22` | `17.250000` | `0.125000` (`1.00`) | `True` | `17.250000` | `0.125000` (`1.00`) | `True` | `0.141602` | `True` |
| `1k` | `1` / `2` | `8.687500` | `0.062500` (`1.00`) | `True` | `8.687500` | `0.125000` (`2.00`) | `False` | `0.093750` | `True` |
| `1k` | `18` / `19` | `25.000000` | `0.125000` (`1.00`) | `True` | `25.000000` | `0.125000` (`1.00`) | `True` | `0.187500` | `True` |
| `1k` | `54` / `55` | `24.125000` | `0.125000` (`1.00`) | `True` | `24.000000` | `0.000000` (`0.00`) | `True` | `0.187500` | `True` |
| `8k` | `6` / `7` | `9.937500` | `0.062500` (`1.00`) | `True` | `10.000000` | `0.125000` (`2.00`) | `False` | `0.096680` | `True` |
| `natural` | `27` / `28` | `20.125000` | `0.000000` (`0.00`) | `True` | `20.125000` | `0.000000` (`0.00`) | `True` | `0.312500` | `True` |
| `natural` | `39` / `40` | `19.125000` | `0.000000` (`0.00`) | `True` | `19.125000` | `0.000000` (`0.00`) | `True` | `0.187500` | `True` |
| `natural` | `55` / `56` | `23.625000` | `0.125000` (`1.00`) | `True` | `23.500000` | `0.000000` (`0.00`) | `True` | `0.316406` | `True` |
| `natural` | `60` / `61` | `21.625000` | `0.000000` (`0.00`) | `True` | `21.625000` | `0.000000` (`0.00`) | `True` | `0.250000` | `True` |

### 4.8 First-Step Comparison vs Existing `results/m5/parity.json`

| Prompt | Metric | Existing `parity.json` | New Step-0 | Delta (New - Existing) | Exact Match |
| --- | --- | ---: | ---: | ---: | :---: |
| `short` | `max_abs_diff` | `0.093750` | `0.093750` | `+0.000000e+00` | `True` |
| `short` | `mean_abs_diff` | `0.01349815` | `0.01349815` | `+0.000000e+00` | `True` |
| `short` | `cosine_similarity` | `0.9999839610` | `0.9999839610` | `+0.000000e+00` | `True` |
| `short` | `stock_margin` / `patched_margin` | `1.687500` / `1.687500` | `1.687500` / `1.687500` | `+0.000000e+00` / `+0.000000e+00` | `True` |
| `short` | `64 tokens identical to baseline` | `64/64` | `stock=True, patched=True` | `—` | `True` |
| `1k` | `max_abs_diff` | `0.093750` | `0.093750` | `+0.000000e+00` | `True` |
| `1k` | `mean_abs_diff` | `0.01447692` | `0.01447692` | `+0.000000e+00` | `True` |
| `1k` | `cosine_similarity` | `0.9999769241` | `0.9999769241` | `+0.000000e+00` | `True` |
| `1k` | `stock_margin` / `patched_margin` | `0.125000` / `0.125000` | `0.125000` / `0.125000` | `+0.000000e+00` / `+0.000000e+00` | `True` |
| `1k` | `64 tokens identical to baseline` | `64/64` | `stock=True, patched=True` | `—` | `True` |
| `8k` | `max_abs_diff` | `0.093750` | `0.093750` | `+0.000000e+00` | `True` |
| `8k` | `mean_abs_diff` | `0.01099072` | `0.01099072` | `+0.000000e+00` | `True` |
| `8k` | `cosine_similarity` | `0.9999802891` | `0.9999802891` | `+0.000000e+00` | `True` |
| `8k` | `stock_margin` / `patched_margin` | `0.062500` / `0.062500` | `0.062500` / `0.062500` | `+0.000000e+00` / `+0.000000e+00` | `True` |
| `8k` | `64 tokens identical to baseline` | `64/64` | `stock=True, patched=True` | `—` | `True` |

All step-0 metrics and all 64 greedy tokens for `short`, `1k`, and `8k` reproduced `results/m5/parity.json` with zero discrepancy.
