# M4 Dense GEMM Summary (`results/m4/`)

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

> **Explicit Scope Disclosure:** M4 benchmarks **DENSE `fp16` and `bf16` GEMMs** (`kernel-lang` 2D blocked threadgroup tiles + `simdgroup_matrix` 8x8 MMA vs native MLX `mx.matmul`), **NOT** the quantized 4-bit op (`Q4_0` / MLX 4-bit affine `quantized_matmul`).

> **Performance Summary:** Across Qwen3.5-9B prefill shapes (`M=512, 2048` in `fp16` and `bf16`), **dense GEMM is 14-21% slower than MLX** (`+14.07%` to `+20.75%` paired latency diff vs `mx.matmul`, reaching `3.70–3.96 TFLOP/s` / `69.9%–74.8%` MFU in `fp16` and `3.04–3.31 TFLOP/s` / `57.4%–62.5%` MFU in `bf16`).

## 1. Scope Delivered

- **Language & Compiler (`lang/ast.py`, `lang/parser.py`, `lang/ir.py`, `lang/ir_m4.py`, `lang/codegen_m4.py`, `lang/codegen_msl.py`, `lang/autotuner_m4.py`):**
  - Added 2D tiled `parallel (bm, bn) in (tile(0..M, BM), tile(0..N, BN))`, 2D/3D double-buffered `shared` threadgroup tensors (`[BM, BK]` and `[2, BM, BK]`) with Apple7 32 KB SRAM enforcement (`KLE0112`), 2D `tile_load`/`tile_store`, `tile_zeros<f32>`, `gemm_tile`, and explicit 8x8 `simdgroup_zeros`, `simdgroup_load`, `simdgroup_mma` (`simdgroup_multiply_accumulate`), and `simdgroup_store` lowering to Contract v0.2 IR ops (`tg_alloc`, `tg_barrier`, `tile_load`, `tile_store`, `tile_zeros`, `simdgroup_load`, `simdgroup_mma`, `simdgroup_store`, `gemm_tile`).
  - Enforced FP32 accumulation (`KLE0109` on `f16`/`bf16` accumulators) and 8x8 / multiple-of-8 tile geometry (`KLE0114`).
  - Emitted zero-branch hoisted coalesced 128-bit (`uint4` / `bfloat4->float4`) fast paths with exact zero-padded OOB tail fallback for arbitrary/odd `(M, N, K)`, optional double-buffering inside 32 KB TG SRAM, L2 panel swizzling, and an `M == 1` split-K vectorized matvec fast path.
- **Documentation Note:** Updated `lang/README.md`. Did **not** modify `eval/docs/` (preserving the verified M3 `±5%` eval doc parity untouched).

## 2. Correctness Summary (FP32-Accumulated, Contract v0.2 Tolerances)

- **Overall Correctness:** **`PASS`**
- **Odd/Small Contract Shapes** (`[1,1,1]`, `[7,13,31]`, `[33,65,127]`, `[256,256,256]`, `[1,17,63]`, `[17,33,65]`, `[63,129,257]`, `[65,127,33]` x `fp16`/`bf16` x 3 `.x` kernels): **`48/48` passed**.
- **Qwen3.5-9B Dense Projections** (`qkv 4096->8192`, `ffn_gate_up 4096->12288`, `ffn_down 12288->4096` x `M=1,512,2048` x `fp16`/`bf16`): **`18/18` passed**.
- **Tolerance Note (Contract v0.2):** `fp16` uses `rtol=0.01`, `bf16` uses `rtol=0.02`; for `K > 256` (`K=4096`: `sqrt(4096/256) = 4.0x`, `K=12288`: `sqrt(12288/256) = 6.928x`), Contract v0.2 scales `atol` by `sqrt(K / 256.0)` while never relaxing `rtol`. Measured max abs error across all 18 Qwen3.5-9B pairs stayed orders of magnitude below even unscaled `atol` (see `results/m4/correctness.json`).

## 3. Autotuner vs Exhaustive Grid (`qkv`, `M=512, N=8192, K=4096`)

| Dtype | Valid Grid Size (`<=32 KB`) | Evals Used | Default Config | Autotuner Winner | Grid Optimum | % of Grid Opt | Gain vs Default (Grid) | Gain vs Default (25-Trial ABBA, 95% CI) | Report |
| --- | :---: | :---: | --- | --- | --- | ---: | ---: | --- | --- |
| `fp16` | `32` | `17/32` (`53.1%`) | `32x32x16_sg2x2_sb_sw1_fp32tg` (`#31`) | `128x64x32_sg4x2_sb_sw4_fp32tg` (`#4`) | `64x64x16_sg2x2_sb_sw4_fp32tg` | **`98.67%`** | **`19.19%`** (`1.2375x`) | `-19.23%` (`[-19.71%, -18.74%]`) | [`autotuner_grid_fp16.md`](./autotuner_grid_fp16.md) |
| `bf16` | `27` | `15/27` (`55.5%`) | `32x32x16_sg2x2_sb_sw1_fp32tg` (`#12`) | `64x128x32_sg4x4_sb_sw4_fp32tg` (`#1`) | `64x128x32_sg4x4_sb_sw4_fp32tg` | **`100.00%`** | **`14.59%`** (`1.1708x`) | `-15.32%` (`[-15.95%, -14.69%]`) | [`autotuner_grid_bf16.md`](./autotuner_grid_bf16.md) |

## 4. Qwen3.5-9B Dense GEMM Performance vs Native MLX `mx.matmul` (ABBA Interleaved, Student-t 95% CI)

Apple M1 Pro hardware ceilings: `F_peak = 5.3 TFLOP/s` (FP16/BF16), `B_peak = 200 GB/s` (DRAM).

| Projection | Dtype | `(M, N, K)` | MLX Med (ms) | KL Med (ms) | Paired Diff (%) | 95% CI (%) | MLX TFLOP/s (MFU %) | KL TFLOP/s (MFU %) | MLX GB/s (BFU %) | KL GB/s (BFU %) | Mem Free (B->A) | Swap Delta (MB) | Thermal |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `qkv` | `fp16` | `(1, 8192, 4096)` | `0.4736` | `0.4630` | `-0.59%` | `[-2.22%, 1.02%]` | `0.14` (`2.6%`) | `0.14` (`2.7%`) | `141.7` (`70.8%`) | `144.9` (`72.4%`) | `56.0%->56.0%` | `0.00` | `nominal` |
| `qkv` | `fp16` | `(512, 8192, 4096)` | `7.6288` | `8.7403` | `14.50%` | `[12.51%, 16.49%]` | `4.50` (`84.9%`) | `3.93` (`74.1%`) | `10.4` (`5.2%`) | `9.1` (`4.5%`) | `56.0%->56.0%` | `0.00` | `nominal` |
| `qkv` | `fp16` | `(2048, 8192, 4096)` | `30.2523` | `34.6437` | `14.74%` | `[14.03%, 15.46%]` | `4.54` (`85.7%`) | `3.96` (`74.8%`) | `3.8` (`1.9%`) | `3.3` (`1.6%`) | `55.0%->55.0%` | `0.00` | `nominal` |
| `ffn_gate_up` | `fp16` | `(1, 12288, 4096)` | `0.6714` | `0.6565` | `-1.52%` | `[-3.03%, -0.01%]` | `0.14` (`2.8%`) | `0.15` (`2.8%`) | `149.9` (`74.9%`) | `153.3` (`76.6%`) | `53.0%->53.0%` | `0.00` | `nominal` |
| `ffn_gate_up` | `fp16` | `(512, 12288, 4096)` | `11.4426` | `13.0827` | `14.07%` | `[13.47%, 14.67%]` | `4.50` (`84.9%`) | `3.93` (`74.3%`) | `10.2` (`5.1%`) | `8.9` (`4.4%`) | `50.0%->50.0%` | `0.00` | `nominal` |
| `ffn_gate_up` | `fp16` | `(2048, 12288, 4096)` | `45.1522` | `52.5908` | `16.41%` | `[14.53%, 18.29%]` | `4.56` (`86.1%`) | `3.92` (`73.9%`) | `3.7` (`1.8%`) | `3.1` (`1.5%`) | `49.0%->47.0%` | `0.00` | `nominal` |
| `ffn_down` | `fp16` | `(1, 4096, 12288)` | `0.4099` | `0.6002` | `46.84%` | `[42.02%, 51.66%]` | `0.24` (`4.6%`) | `0.16` (`3.1%`) | `245.6` (`122.8%`) | `167.7` (`83.8%`) | `47.0%->47.0%` | `0.00` | `nominal` |
| `ffn_down` | `fp16` | `(512, 4096, 12288)` | `11.6112` | `13.9101` | `18.71%` | `[17.15%, 20.28%]` | `4.43` (`83.7%`) | `3.70` (`69.9%`) | `10.1` (`5.0%`) | `8.4` (`4.2%`) | `47.0%->47.0%` | `0.00` | `nominal` |
| `ffn_down` | `fp16` | `(2048, 4096, 12288)` | `45.5626` | `54.1450` | `18.69%` | `[17.96%, 19.43%]` | `4.52` (`85.3%`) | `3.80` (`71.8%`) | `3.6` (`1.8%`) | `3.0` (`1.5%`) | `48.0%->48.0%` | `0.00` | `nominal` |
| `qkv` | `bf16` | `(1, 8192, 4096)` | `0.3446` | `0.4342` | `28.59%` | `[23.88%, 33.29%]` | `0.19` (`3.6%`) | `0.15` (`2.9%`) | `194.8` (`97.4%`) | `154.5` (`77.2%`) | `47.0%->47.0%` | `0.00` | `nominal` |
| `qkv` | `bf16` | `(512, 8192, 4096)` | `8.9760` | `10.4902` | `18.00%` | `[15.68%, 20.31%]` | `3.82` (`72.2%`) | `3.27` (`61.7%`) | `8.8` (`4.4%`) | `7.5` (`3.7%`) | `47.0%->47.0%` | `0.00` | `nominal` |
| `qkv` | `bf16` | `(2048, 8192, 4096)` | `35.5988` | `41.7028` | `16.73%` | `[15.29%, 18.18%]` | `3.86` (`72.8%`) | `3.29` (`62.1%`) | `3.2` (`1.6%`) | `2.8` (`1.4%`) | `47.0%->46.0%` | `0.00` | `nominal` |
| `ffn_gate_up` | `bf16` | `(1, 12288, 4096)` | `0.6521` | `0.6448` | `-0.91%` | `[-2.49%, 0.65%]` | `0.15` (`2.9%`) | `0.15` (`2.9%`) | `154.4` (`77.2%`) | `156.1` (`78.0%`) | `46.0%->46.0%` | `0.00` | `nominal` |
| `ffn_gate_up` | `bf16` | `(512, 12288, 4096)` | `13.5519` | `15.8070` | `16.77%` | `[15.93%, 17.61%]` | `3.80` (`71.7%`) | `3.26` (`61.5%`) | `8.6` (`4.3%`) | `7.4` (`3.7%`) | `46.0%->46.0%` | `0.00` | `nominal` |
| `ffn_gate_up` | `bf16` | `(2048, 12288, 4096)` | `53.9440` | `63.4529` | `17.79%` | `[16.98%, 18.61%]` | `3.82` (`72.1%`) | `3.24` (`61.3%`) | `3.1` (`1.5%`) | `2.6` (`1.3%`) | `46.0%->42.0%` | `0.00` | `nominal` |
| `ffn_down` | `bf16` | `(1, 4096, 12288)` | `0.3830` | `0.6023` | `56.35%` | `[49.93%, 62.77%]` | `0.26` (`4.9%`) | `0.16` (`3.1%`) | `262.8` (`131.4%`) | `167.1` (`83.5%`) | `43.0%->43.0%` | `0.00` | `nominal` |
| `ffn_down` | `bf16` | `(512, 4096, 12288)` | `13.9350` | `16.9174` | `20.75%` | `[18.49%, 23.01%]` | `3.69` (`69.7%`) | `3.04` (`57.4%`) | `8.4` (`4.2%`) | `6.9` (`3.4%`) | `44.0%->43.0%` | `0.00` | `nominal` |
| `ffn_down` | `bf16` | `(2048, 4096, 12288)` | `52.7483` | `62.1627` | `19.04%` | `[16.81%, 21.27%]` | `3.90` (`73.7%`) | `3.31` (`62.5%`) | `3.1` (`1.5%`) | `2.6` (`1.3%`) | `44.0%->42.0%` | `0.00` | `nominal` |

## 5. `llama.cpp` Metal `MUL_MAT` Reference (`test-backend-ops`, MTL0)

- **Comparability Disclosure:** llama.cpp test-backend-ops perf uses hardcoded Llama-3-8B shapes (m=4096, k=14336, n=1 and n=512; not exact Qwen3.5-9B 4096x8192 / 4096x12288 / 12288x4096) AND always multiplies F16/BF16 weights (type_a) against F32 activations (type_b=f32) producing F32 outputs, whereas MLX mx.matmul and kernel-lang dense GEMM use matched fp16/bf16 activations and outputs (with FP32 accumulation). These numbers are reported transparently as a Metal dense-MUL_MAT reference ceiling rather than a strictly identical-dtype head-to-head.

| Weight (`type_a`) | Activation (`type_b`) | GGML `(m, n, k)` | ms/run | TFLOP/s | MFU (%) | GB/s | BFU (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `f16` | `f32` | `(4096, 1, 14336)` | `0.7591` | `0.15` | `2.9%` | `154.8` | `77.4%` |
| `bf16` | `f32` | `(4096, 1, 14336)` | `0.7399` | `0.15` | `2.9%` | `158.8` | `79.4%` |
| `f16` | `f32` | `(4096, 512, 14336)` | `14.7488` | `4.08` | `76.9%` | `10.5` | `5.2%` |
| `bf16` | `f32` | `(4096, 512, 14336)` | `19.0202` | `3.16` | `59.6%` | `8.1` | `4.0%` |

## 6. Apple7 (M1 Pro) Hardware & Language Gaps Reported Plainly

1. **BF16 `simdgroup_bfloat8x8` Register-Spill Cliff on Apple7:** Apple M1 Pro (Apple7, Metal 4) compiles and executes metal::simdgroup_bfloat8x8 with FP32 accumulation correctly, but exhibits a severe ~30-35x register-spill cliff whenever per-simdgroup accumulator tile count exceeds 2x2 (4x 8x8 tiles). Promoting bf16->fp32 in threadgroup memory (bfloat4->float4) and running metal::simdgroup_float8x8 avoids the spill cliff cleanly and achieves ~3.0-3.2 TFLOP/s (~58-60% MFU), at the trade-off of 2x threadgroup SRAM per element (4B vs 2B), which caps double-buffered bf16 tiles under Apple7's 32 KB SRAM ceiling (e.g. 64x64x32 double-buffered requires 35,840 B > 32,768 B and is rejected, while 64x64x16 double-buffered fits at 18,944 B).

| Probe Case (`512x8192x4096`, `bf16`) | TG SRAM (B) | Correct | Latency (ms) | TFLOP/s | MFU (%) |
| --- | ---: | :---: | ---: | ---: | ---: |
| `native_bfloat8x8_32x32_sg2x2` | `2816` | `True` | `13.143` | `2.61` | `49.3%` |
| `native_bfloat8x8_64x64_sg4x2_spill` | `5376` | `True` | `474.679` | `0.07` | `1.3%` |
| `promoted_fp32tg_64x64_sg4x2_db` | `18944` | `True` | `11.026` | `3.11` | `58.7%` |

2. **Double-Buffering vs Apple7 32 KB Threadgroup SRAM Limit:** Double buffering fits cleanly for `BK=16` tiles (`64x64x16_sg2x2_db` at `10,752 B` in `fp16` -> `#5/32`, `3.92 TFLOP/s`; `64x64x16_sg4x2_db` at `18,944 B` in `bf16` -> `#4/27`, `3.20 TFLOP/s`) and halves K-loop barrier count, whereas `BK=32` double-buffered `bf16` tiles (e.g. `64x64x32` at `35,840 B`) exceed Apple7's 32 KB SRAM ceiling and are rejected by compiler/config diagnostics. In the exhaustive grid on Apple M1 Pro, single-buffered tiles with higher threadgroup occupancy per GPU core edged out double buffering (`64x64x16_sg2x2_sb` `#1/32` at `4.02 TFLOP/s` in `fp16`; `64x128x32_sg4x4_sb` `#1/27` at `3.32 TFLOP/s` in `bf16`).
3. **Language Expressiveness Gap:** High-throughput GEMM scheduling choices (L2 panel swizzling, `M==1` split-K specialization, Apple7 `bf16->fp32` TG promotion, and compile-time double-buffered software pipelining) are currently controlled via `GemmTuneConfig` over the declarative `gemm_tile` / `shared` IR rather than hand-written per-thread index arithmetic in `.x`. Explicit raw 8x8 `simdgroup_load`/`simdgroup_mma`/`simdgroup_store` syntax IS supported (`gemm_simdgroup_explicit.x`) for 1-simdgroup-per-tile kernels.
4. **`llama.cpp` `test-backend-ops` Activation Dtype & Shape Mismatch:** `test-backend-ops perf` runs hardcoded `(m=4096, k=14336, n=1|512)` shapes with `type_b=f32` activations rather than `fp16`/`bf16` activations on Qwen3.5-9B shapes.
