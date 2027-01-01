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

## 5. Root-Cause Investigation of the 8k Step-45 Logit Spike

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

### 5.1 Experimental Setup & System Telemetry

- **Scope:** Bounded root-cause diagnosis of the 8k step-45 spike (`max_abs=9.375`, `cosine=0.80694` in Section 4) reusing `kernels/m5/run_m5_parity_steps.py` via sibling script `kernels/m5/run_m5_parity_spike_8k.py` (`models/qwen3.5-9b-mlx-4bit`, `mlx==0.33.0`, `mlx-lm==0.32.2`, git `0c98b49f813e9efe778c669adb809ee85d713ae0`, `fp32_layers=24`, single model load with `gc.collect()` + `mx.clear_cache()` between runs).
- **Raw Data:** [`results/m5/parity_spike_8k.json`](./parity_spike_8k.json) (checkpointed after every run; summary metrics and neighboring-step diagnostics only).
- **`ProcessInfo.thermalState`:** `nominal` -> `nominal` (states observed across `12` checkpoints: `nominal`).
- **`memory_pressure -Q`:** `77.0%` (`System-wide memory free percentage: 77%`) -> `29.0%` (`System-wide memory free percentage: 29%`).
- **`sysctl vm.swapusage`:** `5686.31 MB` (`vm.swapusage: total = 7168.00M  used = 5686.31M  free = 1481.69M  (encrypted)`) -> `6551.62 MB` (`vm.swapusage: total = 7168.00M  used = 6551.62M  free = 616.38M  (encrypted)`).
- **Swap Growth:** final `+865.31 MB`, peak `+897.31 MB` (threshold `> 64.0 MB`, flagged=`True`).

### 5.2 Full A/A Baseline (Stock Prefill + Stock Decode, Run Twice, 4 Prompts x 64 Steps)

| Prompt | Len | A/A Bit-Identical (64 steps) | A/A Matching Tokens | A/A Worst `max_abs` (step 0-idx) | A/A Min Cosine (step 0-idx) | Sec 4 Patched-vs-Stock Worst `max_abs` (step) | Sec 4 Patched-vs-Stock Min Cosine (step) |
| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `short` | `64` | **`True`** | `64/64` | `0.000000` (`t=0`) | `1.00000000` (`t=4`) | `1.718750` (`t=58`) | `0.99500609` (`t=58`) |
| `1k` | `1024` | **`True`** | `64/64` | `0.000000` (`t=0`) | `1.00000000` (`t=5`) | `0.625000` (`t=11`) | `0.99911912` (`t=15`) |
| `8k` | `8192` | **`True`** | `64/64` | `0.000000` (`t=0`) | `1.00000000` (`t=7`) | `9.375000` (`t=45`) | `0.80694194` (`t=45`) |
| `natural` | `208` | **`True`** | `64/64` | `0.000000` (`t=0`) | `1.00000000` (`t=6`) | `4.429688` (`t=50`) | `0.98809266` (`t=50`) |

- **8k A/A vs Section 4 Stock Tokens:** `stock_run_1 == sec4_stock_tokens`: `True`, `stock_run_2 == sec4_stock_tokens`: `True`.
- **8k A/A Detail Around Step 45 (steps 43–47):**

| Step (0-idx) | A/A Bit-Identical | A/A `max_abs` | A/A `mean_abs` | A/A Cosine | A/A `max_abs` Vocab Idx | Stock A Top-1 (Logit, Margin) | Stock B Top-1 (Logit, Margin) |
| :---: | :---: | ---: | ---: | ---: | ---: | --- | --- |
| `43` | `True` | `0.000000` | `0.000000` | `1.00000000` | `0` | `596` ('div', `20.750`, m=`7.938`) | `596` ('div', `20.750`, m=`7.938`) |
| `44` | `True` | `0.000000` | `0.000000` | `1.00000000` | `0` | `29` ('>', `21.750`, m=`4.875`) | `29` ('>', `21.750`, m=`4.875`) |
| `45` | `True` | `0.000000` | `0.000000` | `1.00000000` | `0` | `198` ('\n', `19.125`, m=`4.062`) | `198` ('\n', `19.125`, m=`4.062`) |
| `46` | `True` | `0.000000` | `0.000000` | `1.00000000` | `0` | `510` ('</', `18.375`, m=`4.000`) | `510` ('</', `18.375`, m=`4.000`) |
| `47` | `True` | `0.000000` | `0.000000` | `1.00000000` | `0` | `596` ('div', `21.000`, m=`8.125`) | `596` ('div', `21.000`, m=`8.125`) |

### 5.3 Question (1): Reproducibility of the 8k Step-45 Spike (3x Patched Prefill + Stock Decode)

| Patched Run | Steps Decoded | Step-45 `max_abs` (vs Stock A) | Step-45 `mean_abs` | Step-45 Raw Cosine | Step-45 Centered Cosine | Step-45 `max_abs` Vocab Idx | Bit-Identical vs Patched Run 1 (all steps / step 45) | Decode `M=1` Patched / Stock |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Run `1` | `0..49` | `9.375000` | `1.116421` | `0.80694194` | `0.67479579` | `27961` ('\tHX') | *(reference)* | `0/12201` |
| Run `2` | `0..49` | `9.375000` | `1.116421` | `0.80694194` | `0.67479579` | `27961` ('\tHX') | `True` / `True` (max=`0.000000`) | `0/12201` |
| Run `3` | `0..49` | `9.375000` | `1.116421` | `0.80694194` | `0.67479579` | `27961` ('\tHX') | `True` / `True` (max=`0.000000`) | `0/12201` |

- **Comparison vs Section 4 (`parity_steps.json` 8k step 45):** Section 4 recorded `max_abs=9.375000`, `mean_abs=1.116421`, `cosine=0.80694194`.

### 5.4 Question (2): Distribution Flatness, Top-2 Margin, Entropy, and Max-Diff Vocab Index (8k Steps 43–47)

- **Entropy Definition & Units:** Shannon entropy of the full-vocabulary softmax distribution p_i = exp(z_i - logsumexp(z)) over all V vocabulary logits in float64: H_nats = -sum_{i=0}^{V-1} p_i * ln(p_i) (units: nats, natural logarithm, with 0*ln(0) = 0) and H_bits = H_nats / ln(2) (units: bits, base-2 logarithm); effective vocabulary size / perplexity is exp(H_nats).

| Step | Stock Top-1 (`text`) | Stock Margin (ULPs) | Stock Top-1 Prob | Stock Entropy `H` (nats / bits) | Patched Top-1 (`text`) | Patched Margin (ULPs) | Patched Top-1 Prob | Patched Entropy `H` (nats / bits) | `max_abs` (Vocab Idx, `text`) | TV Dist |
| :---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| `43` | `596` ('div') | `7.938` (`63.5`) | `0.9968` | `0.0400` / `0.0577` | `596` ('div') | `7.875` (`63.0`) | `0.9966` | `0.0426` / `0.0615` | `0.3086` (`185286`, '、『') | `0.000251` |
| `44` | `29` ('>') | `4.875` (`39.0`) | `0.9877` | `0.0950` / `0.1370` | `29` ('>') | `4.875` (`39.0`) | `0.9874` | `0.0976` / `0.1408` | `0.4375` (`3868`, 'uation') | `0.000308` |
| `45` | `198` ('\n') | `4.062` (`32.5`) | `0.9569` | `0.2984` / `0.4304` | `198` ('\n') | `4.125` (`33.0`) | `0.9645` | `0.2476` / `0.3572` | `9.3750` (`27961`, '\tHX') | `0.010278` |
| `46` | `510` ('</') | `4.000` (`32.0`) | `0.9583` | `0.3676` / `0.5303` | `510` ('</') | `4.062` (`32.5`) | `0.9615` | `0.3375` / `0.4869` | `0.8594` (`133`, '�') | `0.003800` |
| `47` | `596` ('div') | `8.125` (`65.0`) | `0.9977` | `0.0304` / `0.0438` | `596` ('div') | `8.062` (`64.5`) | `0.9976` | `0.0317` / `0.0457` | `0.4062` (`6599`, ' components') | `0.000156` |

**Step-45 Logit Vector & Top-5 Max-Diff Vocab Entries (Patched Run 1 vs Stock A):**

- **Global Logit Stats (Step 45):** Stock mean=`-1.1628`, std=`1.5276`, min/max=`[-8.938, 19.125]`, L2=`956.65`; Patched mean=`-1.6565`, std=`1.7178`, min/max=`[-9.875, 19.000]`, L2=`1189.18`.
- **Signed Diff Stats (Patched − Stock, Step 45):** mean=`-0.4937`, std=`1.3202`; raw cosine=`0.80694194`, mean-centered cosine (Pearson r)=`0.67479579`, KL(Stock‖Patched)=`0.010674` nats, TV distance=`0.010278`, max prob diff=`0.007609` (at vocab idx `198`).

| Rank by `|diff|` | Vocab Idx | Token | Stock Logit (Rank, Prob) | Patched Logit (Rank, Prob) | Signed Diff (`P - S`) | `|diff|` |
| :---: | ---: | --- | --- | --- | ---: | ---: |
| `1` | `27961` | '\tHX' | `4.1562` (r=`1103`, p=`3.020e-07`) | `-5.2188` (r=`245180`, p=`2.926e-11`) | `-9.3750` | `9.3750` |
| `2` | `58795` | 'HX' | `5.9375` (r=`377`, p=`1.793e-06`) | `-2.6562` (r=`179152`, p=`3.794e-10`) | `-8.5938` | `8.5938` |
| `3` | `51426` | ' hx' | `6.3438` (r=`293`, p=`2.692e-06`) | `-2.0469` (r=`142271`, p=`6.978e-10`) | `-8.3906` | `8.3906` |
| `4` | `4619` | ' tag' | `9.6250` (r=`31`, p=`7.162e-05`) | `1.6719` (r=`8636`, p=`2.876e-08`) | `-7.9531` | `7.9531` |
| `5` | `56453` | 'hx' | `4.5938` (r=`835`, p=`4.677e-07`) | `-3.2812` (r=`209138`, p=`2.031e-10`) | `-7.8750` | `7.8750` |

### 5.5 Question (3): Prefill State vs Decode Noise & Post-Prefill Cache Diff (8k Prompt)

- **Cache Relative Diff Formula & Unused-Capacity Exclusion:** For each active post-prefill cache tensor (for KVCache: keys[..., :offset, :] and values[..., :offset, :] strictly excluding unused pre-allocated capacity beyond offset; for ArraysCache: each non-None slot [conv_state, recurrent_state]), let S be the stock tensor and P be the patched tensor converted to float64. max_abs = max(|P - S|); rel_l2 = ||P - S||_2 / max(||S||_2, 1e-12); rel_max_abs = max(|P - S|) / max(max(|S|), 1e-12).

- **Stock-vs-Stock Post-Prefill Cache Baseline (8k):** `all_bit_identical=True`, worst `max_abs=0.000000e+00`, worst `rel_l2=0.000000e+00`.
- **Patched-vs-Stock Post-Prefill Cache Summary (8k, `32` layers):** `all_bit_identical=False`, worst `max_abs=1.312500` (layer `27` `KVCache.values`, `rel_l2=8.243009e-03`, `rel_max_abs=1.262019e-02`).

| Layer | Cache Type | Tensor | Active Shape (Alloc Cap / Offset) | `max_abs` | `mean_abs` | `rel_l2` | `rel_max_abs` |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| `0` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.125000` | `8.202757e-04` | `1.063020e-03` | `2.336449e-03` |
| `0` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.049032` | `4.682753e-05` | `2.082722e-03` | `9.359062e-04` |
| `1` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.015625` | `1.213854e-03` | `4.025967e-03` | `2.272727e-03` |
| `1` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.003686` | `6.850407e-06` | `5.611797e-03` | `2.232865e-03` |
| `2` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.031250` | `2.255082e-03` | `5.458326e-03` | `4.608295e-03` |
| `2` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.005213` | `9.350296e-06` | `7.749309e-03` | `1.056172e-02` |
| `3` | `KVCache` | `keys` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.140625` | `8.198640e-03` | `8.460268e-03` | `1.066351e-02` |
| `3` | `KVCache` | `values` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.250000` | `7.194844e-03` | `1.174286e-02` | `2.234637e-02` |
| `4` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.062500` | `5.699843e-03` | `1.177292e-02` | `9.615385e-03` |
| `4` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.004532` | `1.751833e-05` | `1.098745e-02` | `6.558379e-03` |
| `5` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.093750` | `6.604344e-03` | `1.040472e-02` | `1.293103e-02` |
| `5` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.003149` | `1.801425e-05` | `9.883149e-03` | `4.450505e-03` |
| `6` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.062500` | `6.240899e-03` | `1.006302e-02` | `7.246377e-03` |
| `6` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.002908` | `2.069885e-05` | `1.037197e-02` | `2.279371e-03` |
| `7` | `KVCache` | `keys` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.328125` | `1.267921e-02` | `1.147613e-02` | `2.196653e-02` |
| `7` | `KVCache` | `values` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.359375` | `7.307794e-03` | `1.318190e-02` | `1.349765e-02` |
| `8` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.082031` | `7.916333e-03` | `1.203919e-02` | `1.009615e-02` |
| `8` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.010551` | `3.706972e-05` | `7.556737e-03` | `1.544503e-03` |
| `9` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.068359` | `7.390701e-03` | `1.145207e-02` | `5.976776e-03` |
| `9` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.003514` | `2.427537e-05` | `1.041234e-02` | `5.105333e-03` |
| `10` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.062500` | `6.990511e-03` | `1.122795e-02` | `5.291005e-03` |
| `10` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.008308` | `2.383145e-05` | `1.195087e-02` | `1.513067e-02` |
| `11` | `KVCache` | `keys` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.437500` | `1.676178e-02` | `1.469084e-02` | `2.834008e-02` |
| `11` | `KVCache` | `values` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.326172` | `8.001566e-03` | `1.555681e-02` | `8.103649e-03` |
| `12` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.066406` | `7.487074e-03` | `1.116068e-02` | `6.250000e-03` |
| `12` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.004005` | `2.265598e-05` | `9.385883e-03` | `5.984318e-03` |
| `13` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.072266` | `7.325565e-03` | `1.155470e-02` | `6.607143e-03` |
| `13` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.004825` | `1.668852e-05` | `1.030957e-02` | `8.814199e-03` |
| `14` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.093750` | `7.470406e-03` | `1.101580e-02` | `8.928571e-03` |
| `14` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.006497` | `2.085568e-05` | `1.095340e-02` | `1.237636e-02` |
| `15` | `KVCache` | `keys` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.394531` | `1.846986e-02` | `1.662853e-02` | `3.005952e-02` |
| `15` | `KVCache` | `values` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.343018` | `1.028053e-02` | `1.707266e-02` | `8.967780e-03` |
| `16` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.071289` | `6.933192e-03` | `9.711436e-03` | `7.866379e-03` |
| `16` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.002396` | `2.054476e-05` | `9.774074e-03` | `6.781841e-03` |
| `17` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.085938` | `8.247917e-03` | `1.041836e-02` | `7.681564e-03` |
| `17` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.004098` | `1.883962e-05` | `1.159836e-02` | `1.430119e-02` |
| `18` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.073242` | `7.907529e-03` | `9.772389e-03` | `6.040593e-03` |
| `18` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.006323` | `1.894145e-05` | `8.951122e-03` | `1.075033e-02` |
| `19` | `KVCache` | `keys` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.406250` | `1.860540e-02` | `1.646788e-02` | `2.272727e-02` |
| `19` | `KVCache` | `values` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.500000` | `1.406571e-02` | `1.323789e-02` | `8.928571e-03` |
| `20` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.097656` | `9.479131e-03` | `7.304158e-03` | `6.510417e-03` |
| `20` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.016959` | `8.946764e-05` | `1.042941e-02` | `7.107910e-03` |
| `21` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.078125` | `8.787586e-03` | `6.833956e-03` | `4.960317e-03` |
| `21` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.011573` | `7.275191e-05` | `9.488297e-03` | `2.825255e-03` |
| `22` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.071777` | `8.464469e-03` | `7.658610e-03` | `4.745610e-03` |
| `22` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.006282` | `4.945855e-05` | `1.193337e-02` | `6.409954e-03` |
| `23` | `KVCache` | `keys` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.498047` | `1.654654e-02` | `1.551705e-02` | `3.390957e-02` |
| `23` | `KVCache` | `values` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.654297` | `1.437571e-02` | `9.924968e-03` | `2.060778e-02` |
| `24` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.125000` | `8.645505e-03` | `6.316551e-03` | `6.896552e-03` |
| `24` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.027393` | `1.468804e-04` | `1.246184e-02` | `1.361075e-02` |
| `25` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.093750` | `8.614413e-03` | `5.727570e-03` | `4.716981e-03` |
| `25` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.020271` | `1.340583e-04` | `1.279670e-02` | `7.554101e-03` |
| `26` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.125000` | `7.933471e-03` | `6.197713e-03` | `7.518797e-03` |
| `26` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.030942` | `8.998512e-05` | `9.758583e-03` | `6.696523e-03` |
| `27` | `KVCache` | `keys` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.250000` | `1.422681e-02` | `1.344510e-02` | `1.960784e-02` |
| `27` | `KVCache` | `values` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `1.312500` | `2.542653e-02` | `8.243009e-03` | `1.262019e-02` |
| `28` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.125000` | `1.031647e-02` | `5.998562e-03` | `3.496503e-03` |
| `28` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.015652` | `1.030911e-04` | `8.202783e-03` | `4.663804e-03` |
| `29` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.070312` | `8.516124e-03` | `6.948410e-03` | `5.408654e-03` |
| `29` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.008143` | `4.829240e-05` | `8.735737e-03` | `5.155781e-03` |
| `30` | `ArraysCache` | `conv_state` | `[1, 3, 8192]` (fixed-size) | `0.125000` | `9.632720e-03` | `6.322284e-03` | `5.291005e-03` |
| `30` | `ArraysCache` | `recurrent_state` | `[1, 32, 128, 128]` (fixed-size) | `0.006194` | `5.801961e-05` | `8.656231e-03` | `4.515999e-03` |
| `31` | `KVCache` | `keys` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.281250` | `1.236466e-02` | `1.192130e-02` | `2.960526e-02` |
| `31` | `KVCache` | `values` | `[1, 4, 8192, 256]` (cap=8192, off=8192, excl=0) | `0.750000` | `1.974383e-02` | `6.109885e-03` | `1.276596e-02` |

### 5.6 Root-Cause Verdict & Caveats

- **A/A Self-Noise Baseline:** Stock prefill + stock decode is **bit-identical (`max_abs = 0.0`)** across all 4 prompts x 64 steps (`short`, `1k`, `8k`, `natural`), including 8k step 45. Decode-side GPU non-determinism is zero.
- **(1) Reproducibility:** Across `3` independent patched 8k runs, step 45 produced `max_abs = [9.375000, 9.375000, 9.375000]` and `cosine = [0.80694194, 0.80694194, 0.80694194]` — all 3 patched runs were bit-identical to each other across all decoded steps and matched Section 4 exactly.
- **(2) Distribution Sharpness at Step 45:** Step 45 is **not** a near-tie or flat distribution: both stacks strongly predict token `198` ('\n') with top-2 margin `4.062` (stock, `32.5` bf16 ULPs, `p_top1=0.9569`, `H=0.2984` nats / `0.4304` bits) and `4.125` (patched, `33.0` bf16 ULPs, `p_top1=0.9645`, `H=0.2476` nats / `0.3572` bits); TV distance between softmax distributions is `0.010278` (`KL=0.010674` nats), while raw cosine is `0.806942` vs mean-centered cosine `0.674796` (mean signed logit shift `-0.4937`). The `max_abs=9.3750` outlier occurs in the deep low-probability tail at vocab index `27961` ('\tHX', stock `logit=4.1562`, rank `1103`, `p=3.020e-07` -> patched `logit=-5.2188`, rank `245180`, `p=2.926e-11`), whereas the winning top-1 token `198` ('\n') shifted by only `-0.125` (`1.0` bf16 ULP).
- **(3) Root Cause (Prefill State vs Decode Noise):** The step-45 spike originates from deterministic **prefill-state difference** amplified through 45 autoregressive stock-decode steps (stock-vs-stock self-noise at step 45 is strictly `0.0`). Directly after 8k prefill, patched vs stock cache differs across layers (overall worst `max_abs=1.3125` at L27 `KVCache.values`; by tensor type: `ArraysCache.conv_state`: worst `rel_l2=1.204e-02` (L8, `max_abs=0.0820`), `ArraysCache.recurrent_state`: worst `rel_l2=1.280e-02` (L25, `max_abs=0.0203`), `KVCache.keys`: worst `rel_l2=1.663e-02` (L15, `max_abs=0.3945`), `KVCache.values`: worst `rel_l2=1.707e-02` (L15, `max_abs=0.3430`)), while stock-vs-stock post-prefill cache is strictly bit-identical (`0.0`).
- **Caveats:** Single synthetic 8k prompt (`_make_prompt_tokens(8192)`), which enters a repetitive `</div>\n` loop where step 45 is a periodic `\n` token; repeated patched runs decoded through step 49 (`gen_tokens=50`) rather than 64 to conserve memory/time (A/A ran full 4 x 64 steps); swap grew by `+865.31 MB` final / `+897.31 MB` peak (exceeding the `64 MB` telemetry flag threshold, though well under the `+2048 MB` abort guard and down 62% from Section 4's `+2265.25 MB`); thermal gating uses `ProcessInfo.thermalState` only (`powermetrics` GPU frequency unavailable without passwordless sudo).
