# M5 Activation Range & FP16-Staging Audit (`results/m5/activation_range.md`)

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

- **Model:** `models/qwen3.5-9b-mlx-4bit` (`mlx==0.33.0`, `mlx-lm==0.32.2`)
- **Git Commit (base):** `edc5f6b8345f9ce65ed536ca61d9bff5b75455b6`
- **Kernels Audited:** `half=64x64x32_sg2x2_sw4_vw2_pf1_half`, `float=64x64x32_sg2x2_sw4_vw2_pf1_float`
- **QuantizedLinear Layers Audited:** `249` (`249` checked at `M > 1`)
- **FP16 Absmax Threshold:** `60000` (FP16 finite max = `65504`)
- **Global Max Input Absmax:** **`302.0000`** at `language_model.model.layers.26.mlp.down_proj`
- **Layers Exceeding Absmax Threshold (`> 60000`):** `0`
- **Layers With Non-Finite FP16-Staged Output:** `0`
- **Max Isolated FP16-Staged vs Stock Output Diff:** **`1.000000`** at `language_model.model.layers.31.mlp.down_proj`
- **Layers Configured for FP32 Staging (`tg_dtype="float"`):** `0`
- **System Telemetry:** thermal `nominal` -> `nominal`, mem free `71.0%` -> `23.0%`, swap `8195.50` -> `9408.25 MB` (delta `+1212.75 MB`, flagged=`True`)

## FP32 Staging Overrides

None — all 249 `QuantizedLinear` layers remain well below the FP16 dynamic-range threshold (`60,000`) with bounded `bf16` ULP-level isolated output difference under `tg_dtype="half"`.

## Prompts Audited

| Prompt | Length (tokens) | Source |
| --- | ---: | --- |
| `short` | `52` | `SHORT_PROMPT_TEXT (tokenized)` |
| `1k` | `1024` | `model/profile_mlxlm.py::_make_prompt_tokens(1024, vocab_size)` |
| `8k` | `8192` | `model/profile_mlxlm.py::_make_prompt_tokens(8192, vocab_size)` |

## Top 20 Layers by Global Activation Absmax

| Rank | Layer | Shape `(N, K)` | Short Absmax | 1k Absmax | 8k Absmax | Global Absmax | Half Max Diff | Staging |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `language_model.model.layers.26.mlp.down_proj` | `(4096, 12288)` | `302.0000` | `59.2500` | `103.5000` | `302.0000` | `0.125000` | `half` |
| 2 | `language_model.model.layers.31.mlp.down_proj` | `(4096, 12288)` | `75.5000` | `249.0000` | `253.0000` | `253.0000` | `1.000000` | `half` |
| 3 | `language_model.model.layers.27.mlp.down_proj` | `(4096, 12288)` | `161.0000` | `46.5000` | `72.5000` | `161.0000` | `0.062500` | `half` |
| 4 | `language_model.model.layers.30.linear_attn.out_proj` | `(4096, 4096)` | `30.7500` | `24.7500` | `108.0000` | `108.0000` | `0.125000` | `half` |
| 5 | `language_model.model.layers.22.mlp.down_proj` | `(4096, 12288)` | `101.5000` | `67.5000` | `67.5000` | `101.5000` | `0.031250` | `half` |
| 6 | `language_model.model.layers.27.self_attn.o_proj` | `(4096, 4096)` | `90.0000` | `57.0000` | `81.0000` | `90.0000` | `0.500000` | `half` |
| 7 | `language_model.model.layers.30.mlp.down_proj` | `(4096, 12288)` | `46.7500` | `63.5000` | `81.5000` | `81.5000` | `0.250000` | `half` |
| 8 | `language_model.model.layers.24.mlp.down_proj` | `(4096, 12288)` | `35.7500` | `50.7500` | `81.5000` | `81.5000` | `0.015625` | `half` |
| 9 | `language_model.model.layers.15.self_attn.v_proj` | `(1024, 4096)` | `73.5000` | `68.5000` | `68.5000` | `73.5000` | `0.031250` | `half` |
| 10 | `language_model.model.layers.15.self_attn.k_proj` | `(1024, 4096)` | `73.5000` | `68.5000` | `68.5000` | `73.5000` | `0.062500` | `half` |
| 11 | `language_model.model.layers.15.self_attn.q_proj` | `(8192, 4096)` | `73.5000` | `68.5000` | `68.5000` | `73.5000` | `0.125000` | `half` |
| 12 | `language_model.model.layers.3.self_attn.v_proj` | `(1024, 4096)` | `73.5000` | `68.5000` | `69.0000` | `73.5000` | `0.031250` | `half` |
| 13 | `language_model.model.layers.3.self_attn.k_proj` | `(1024, 4096)` | `73.5000` | `68.5000` | `69.0000` | `73.5000` | `0.062500` | `half` |
| 14 | `language_model.model.layers.3.self_attn.q_proj` | `(8192, 4096)` | `73.5000` | `68.5000` | `69.0000` | `73.5000` | `0.125000` | `half` |
| 15 | `language_model.model.layers.23.mlp.down_proj` | `(4096, 12288)` | `39.2500` | `72.0000` | `72.0000` | `72.0000` | `0.062500` | `half` |
| 16 | `language_model.model.layers.11.self_attn.v_proj` | `(1024, 4096)` | `71.5000` | `68.5000` | `68.5000` | `71.5000` | `0.062500` | `half` |
| 17 | `language_model.model.layers.11.self_attn.k_proj` | `(1024, 4096)` | `71.5000` | `68.5000` | `68.5000` | `71.5000` | `0.031250` | `half` |
| 18 | `language_model.model.layers.11.self_attn.q_proj` | `(8192, 4096)` | `71.5000` | `68.5000` | `68.5000` | `71.5000` | `0.125000` | `half` |
| 19 | `language_model.model.layers.29.mlp.down_proj` | `(4096, 12288)` | `32.2500` | `66.0000` | `68.0000` | `68.0000` | `0.062500` | `half` |
| 20 | `language_model.model.layers.28.linear_attn.out_proj` | `(4096, 4096)` | `66.5000` | `67.5000` | `67.5000` | `67.5000` | `0.250000` | `half` |

## Top 20 Layers by Isolated FP16-Staged vs Stock Output Diff

| Rank | Layer | Shape `(N, K)` | Out Peak | Half Max Diff | Half Mean Diff | Rel to Peak | Global Absmax | Staging |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `language_model.model.layers.31.mlp.down_proj` | `(4096, 12288)` | `239.0000` | `1.000000` | `0.002698` | `0.004184` | `253.0000` | `half` |
| 2 | `language_model.model.layers.27.self_attn.o_proj` | `(4096, 4096)` | `109.5000` | `0.500000` | `0.000523` | `0.006711` | `90.0000` | `half` |
| 3 | `language_model.model.layers.27.self_attn.v_proj` | `(1024, 4096)` | `104.5000` | `0.500000` | `0.002297` | `0.005181` | `60.2500` | `half` |
| 4 | `language_model.model.layers.31.self_attn.v_proj` | `(1024, 4096)` | `58.0000` | `0.250000` | `0.001980` | `0.005000` | `49.7500` | `half` |
| 5 | `language_model.model.layers.30.mlp.down_proj` | `(4096, 12288)` | `49.2500` | `0.250000` | `0.000796` | `0.005102` | `81.5000` | `half` |
| 6 | `language_model.model.layers.28.linear_attn.out_proj` | `(4096, 4096)` | `56.2500` | `0.250000` | `0.000442` | `0.004878` | `67.5000` | `half` |
| 7 | `language_model.model.layers.28.linear_attn.in_proj_qkv` | `(8192, 4096)` | `53.7500` | `0.250000` | `0.001550` | `0.005917` | `41.2500` | `half` |
| 8 | `language_model.model.layers.8.linear_attn.in_proj_qkv` | `(8192, 4096)` | `52.2500` | `0.250000` | `0.000772` | `0.004785` | `50.5000` | `half` |
| 9 | `language_model.model.layers.0.linear_attn.in_proj_qkv` | `(8192, 4096)` | `63.7500` | `0.250000` | `0.001250` | `0.004367` | `56.0000` | `half` |
| 10 | `language_model.lm_head` | `(248320, 4096)` | `23.1250` | `0.125000` | `0.002387` | `0.005780` | `65.5000` | `half` |
| 11 | `language_model.model.layers.31.mlp.up_proj` | `(12288, 4096)` | `24.8750` | `0.125000` | `0.000974` | `0.005319` | `48.5000` | `half` |
| 12 | `language_model.model.layers.31.mlp.gate_proj` | `(12288, 4096)` | `27.5000` | `0.125000` | `0.001113` | `0.005155` | `48.5000` | `half` |
| 13 | `language_model.model.layers.31.self_attn.o_proj` | `(4096, 4096)` | `34.0000` | `0.125000` | `0.001145` | `0.004785` | `33.7500` | `half` |
| 14 | `language_model.model.layers.31.self_attn.q_proj` | `(8192, 4096)` | `29.7500` | `0.125000` | `0.001164` | `0.005102` | `49.7500` | `half` |
| 15 | `language_model.model.layers.30.linear_attn.out_proj` | `(4096, 4096)` | `33.7500` | `0.125000` | `0.000570` | `0.004098` | `108.0000` | `half` |
| 16 | `language_model.model.layers.30.linear_attn.in_proj_qkv` | `(8192, 4096)` | `33.5000` | `0.125000` | `0.001404` | `0.004587` | `50.5000` | `half` |
| 17 | `language_model.model.layers.28.mlp.down_proj` | `(4096, 12288)` | `23.3750` | `0.125000` | `0.000631` | `0.005348` | `55.7500` | `half` |
| 18 | `language_model.model.layers.28.linear_attn.in_proj_z` | `(4096, 4096)` | `18.1250` | `0.125000` | `0.001465` | `0.007519` | `41.2500` | `half` |
| 19 | `language_model.model.layers.27.self_attn.q_proj` | `(8192, 4096)` | `28.0000` | `0.125000` | `0.001146` | `0.005263` | `60.2500` | `half` |
| 20 | `language_model.model.layers.26.mlp.down_proj` | `(4096, 12288)` | `276.0000` | `0.125000` | `0.000561` | `0.002155` | `302.0000` | `half` |
