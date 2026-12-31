# M5 4-Bit Affine Quantized Matmul Summary (`results/m5/`)

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

> **Scope:** Per-op 4-bit affine quantized matmul in MLX's exact format (`group_size=64`, `bits=4`, `bf16` scales/biases, `uint32` little-endian packed weights, `transpose=True`, FP32 accumulation per Contract v0.2) written in `kernel-lang` (`kernels/m5/qmm_4bit_affine.x`) vs `mx.quantized_matmul` on real Qwen3.5-9B weights (`models/qwen3.5-9b-mlx-4bit/`). End-to-end `mlx-lm` benchmarking is **not** run in M5.

> **STOP RULE & `>=10%` Gate Verdict:** **YES — `ffn_gate_up` clears `>=10%` faster than `mx.quantized_matmul` across all three prefill lengths (`M=512, 2048, 8192`) with the 95% Student-t CI strictly above zero** (in fact, the entire 95% CI exceeds 10% speedup on all M values; STOP RULE cleared -> proceeded to `qkv`, `4096x4096`, and `ffn_down`).

## 1. Language Additions & Kernel Architecture

- **Bit Ops & Unsigned Types (`lang/lexer.py`, `lang/parser.py`, `lang/ast.py`, `lang/ir.py`, `lang/ir_m3.py`, `lang/ir_m5.py`, `lang/codegen_msl.py`):**
  - Added bitwise operators (`&`, `|`, `^`, `<<`, `>>`, `~`), hexadecimal integer literals (`0x...`), unsigned `u16` alongside `u32`/`u8`, signed (`shr_s`) vs unsigned (`shr_u`) right shifts, and `popcount(x)`.
  - Added nibble unpack & affine dequant primitives (`unpack_u4(word, lane)`, `unpack_bits(word, lane, bits)`, `dequant_affine(q, scale, bias)`) and 2D cooperative quantized tile dequant (`tile_dequant_q4(...)`), lowering to Contract v0.2 IR ops (`packed_load_u4`, `group_scale_load`, `group_bias_load`, `unpack_bits`, `dequant_affine`). Unblocks T14 (`q4_group_dequant`) and T15 (`q4_group_matvec`).
- **Apple7 4-Bit Affine QMM Kernel (`kernels/m5/qmm_4bit_affine.x`, `lang/codegen_m5.py`):**
  - Winning config: `64x64x32_sg2x2_sw4_vw2_pf1_half` (`BM=64`, `BN=64`, `BK=32`, `WMxWN=2x2`, `tg_size=128`, `swizzle=4`, `vec_w=2`, `prefetch=True`, `tg_dtype=half`, TG SRAM = `9728 B` <= `32,768 B`).
  - Key Apple7 wins over MLX's `bf16` QMM: (1) avoids Apple7's `simdgroup_bfloat8x8` register-spill cliff by converting `bf16` activations & dequantized 4-bit weights into `half` TG tiles (`10`-bit mantissa > `bf16`'s `7`-bit mantissa; real Qwen3.5-9B scales `<= 0.082`, biases `<= 0.74`) fed into `simdgroup_half8x8 -> simdgroup_float8x8` FP32 accumulators; (2) exploits `BK=32 <= group_size=64` so each K-tile touches 1 group (1 scale + 1 bias per weight row); (3) vectorized `uint2` weight loads + 16-bit `ushort2` ALU nibble unpack + transposed `Sb[BK, BN+8]` so `simdgroup_load(..., transpose=false)` runs conflict-free; (4) register-prefetched K-loop overlapping next-tile global loads with MMA compute inside `9,728 B` SRAM (allowing 3 resident threadgroups per GPU core).

## 2. Correctness Verification (Contract v0.2 Tolerances)

- **Overall Correctness:** **`PASS`**
- **Odd/Small Shapes** (`1x1x64`, `7x13x64`, `17x33x128`, `33x65x192`, `63x127x256`, `65x129x64`, `128x128x128` x `bf16`/`fp16` x `half`/`float` TG): **`28/28` passed**.
- **Real Qwen3.5-9B Weights** (`ffn_gate_up`, `qkv`, `4096x4096`, `ffn_down` x `M=1, 65, 512, 2048`, `bf16`): **`16/16` passed**.
- **Precision Note (`half` TG vs `float` TG):** On real Qwen3.5-9B weights (`bf16`), `half` TG achieves identical `max_abs_err` (`0.03125` = 1 `bf16` ULP at `|y| ~ 4`) to `float` TG because `half` has 10 mantissa bits vs `bf16`'s 7 mantissa bits and FP32 accumulation is preserved in `simdgroup_float8x8`.

## 3. Focused Tuning Pass (`ffn_gate_up`, Real Weights, `M=512` & Top-3 `M=2048` Confirm)

- Tuning memory/thermal gate: mem free `51.0%` -> `48.0%`, swap delta `0.00 MB` (flagged `False`), thermal `nominal` -> `nominal`.

| Config | TG SRAM (B) | `M=512` Med (ms) | `M=512` TF/s (MFU %) | `M=2048` Med (ms) | `M=2048` TF/s (MFU %) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `64x64x32_sg2x2_sw1_vw2_pf1_half` | `9728` | `13.480` | `3.823` (`72.1%`) | `52.793` | `3.904` (`73.6%`) |
| `64x64x32_sg2x2_sw8_vw2_pf1_half` | `9728` | `13.493` | `3.819` (`72.0%`) | `52.756` | `3.907` (`73.7%`) |
| `64x64x32_sg2x2_sw4_vw2_pf1_half` | `9728` | `13.502` | `3.817` (`72.0%`) | `52.719` | `3.910` (`73.7%`) |
| `64x64x16_sg2x2_sw4_vw1_pf1_half` | `5376` | `13.789` | `3.737` (`70.5%`) | — | — |
| `64x128x32_sg2x4_sw4_vw2_pf0_half` | `13824` | `13.906` | `3.706` (`69.9%`) | — | — |
| `64x64x32_sg2x2_sw4_vw2_pf0_half` | `9728` | `14.043` | `3.670` (`69.2%`) | — | — |
| `64x64x32_sg2x2_sw4_vw1_pf1_half` | `9728` | `14.289` | `3.606` (`68.0%`) | — | — |
| `128x64x32_sg4x2_sw4_vw1_pf1_half` | `14848` | `14.499` | `3.554` (`67.0%`) | — | — |
| `64x128x32_sg2x4_sw4_vw2_pf1_half` | `13824` | `14.643` | `3.519` (`66.4%`) | — | — |
| `128x64x32_sg4x2_sw4_vw2_pf1_half` | `14848` | `14.998` | `3.436` (`64.8%`) | — | — |
| `64x64x32_sg4x2_sw4_vw1_pf0_float` | `19456` | `15.656` | `3.291` (`62.1%`) | — | — |

## 4. Qwen3.5-9B 4-Bit Affine Prefill ABBA Benchmarks vs `mx.quantized_matmul`

Apple M1 Pro hardware ceilings: `F_peak = 5.3 TFLOP/s` (FP16/FP32), `B_peak = 200 GB/s` (DRAM). Negative paired diff means `kernel-lang` is faster (lower latency) than `mx.quantized_matmul`.

| Projection | `(M, N, K)` | MLX Med (ms) | KL Med (ms) | Speedup | Paired Diff (%) | 95% CI (%) | MLX TF/s (MFU %) | KL TF/s (MFU %) | Max Abs Err | Mem Free (B->A) | Swap Delta (MB) | Thermal | Report |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | :---: | ---: | :---: | --- |
| `ffn_gate_up` | `(512, 12288, 4096)` | `18.532` | `13.534` | **`1.369x`** | **`-26.93%`** | `[-27.18%, -26.67%]` | `2.781` (`52.4%`) | `3.808` (`71.8%`) | `0.03125` | `48.0%->49.0%` | `-8.00` | `nominal` | [`abba_ffn_gate_up_m512.md`](./abba_ffn_gate_up_m512.md) |
| `ffn_gate_up` | `(2048, 12288, 4096)` | `72.597` | `52.766` | **`1.375x`** | **`-27.48%`** | `[-27.85%, -27.10%]` | `2.839` (`53.5%`) | `3.906` (`73.7%`) | `0.03125` | `44.0%->44.0%` | `0.00` | `nominal` | [`abba_ffn_gate_up_m2048.md`](./abba_ffn_gate_up_m2048.md) |
| `ffn_gate_up` | `(8192, 12288, 4096)` | `289.065` | `209.637` | **`1.378x`** | **`-27.49%`** | `[-27.62%, -27.37%]` | `2.852` (`53.8%`) | `3.933` (`74.2%`) | `0.03125` | `25.0%->42.0%` | `-152.00` | `nominal` | [`abba_ffn_gate_up_m8192.md`](./abba_ffn_gate_up_m8192.md) |
| `qkv` | `(512, 8192, 4096)` | `12.469` | `9.158` | **`1.361x`** | **`-26.64%`** | `[-26.93%, -26.35%]` | `2.755` (`51.9%`) | `3.751` (`70.7%`) | `0.06250` | `42.0%->42.0%` | `-120.06` | `nominal` | [`abba_qkv_m512.md`](./abba_qkv_m512.md) |
| `qkv` | `(2048, 8192, 4096)` | `48.526` | `35.348` | **`1.372x`** | **`-27.11%`** | `[-27.21%, -27.00%]` | `2.832` (`53.4%`) | `3.888` (`73.3%`) | `0.06250` | `40.0%->41.0%` | `-24.00` | `nominal` | [`abba_qkv_m2048.md`](./abba_qkv_m2048.md) |
| `qkv` | `(8192, 8192, 4096)` | `192.783` | `139.980` | **`1.377x`** | **`-27.44%`** | `[-27.57%, -27.30%]` | `2.851` (`53.8%`) | `3.927` (`74.1%`) | `0.06250` | `26.0%->37.0%` | `-72.00` | `nominal` | [`abba_qkv_m8192.md`](./abba_qkv_m8192.md) |
| `4096x4096` | `(512, 4096, 4096)` | `6.418` | `4.739` | **`1.354x`** | **`-26.05%`** | `[-26.37%, -25.73%]` | `2.676` (`50.5%`) | `3.624` (`68.3%`) | `0.12500` | `36.0%->37.0%` | `-16.00` | `nominal` | [`abba_4096x4096_m512.md`](./abba_4096x4096_m512.md) |
| `4096x4096` | `(2048, 4096, 4096)` | `24.478` | `17.906` | **`1.367x`** | **`-26.80%`** | `[-26.95%, -26.65%]` | `2.807` (`52.9%`) | `3.837` (`72.4%`) | `0.12500` | `37.0%->38.0%` | `-8.00` | `nominal` | [`abba_4096x4096_m2048.md`](./abba_4096x4096_m2048.md) |
| `4096x4096` | `(8192, 4096, 4096)` | `96.476` | `70.341` | **`1.371x`** | **`-27.16%`** | `[-27.38%, -26.95%]` | `2.849` (`53.7%`) | `3.907` (`73.7%`) | `0.25000` | `32.0%->30.0%` | `-208.00` | `nominal` | [`abba_4096x4096_m8192.md`](./abba_4096x4096_m8192.md) |
| `ffn_down` | `(512, 4096, 12288)` | `18.577` | `13.605` | **`1.365x`** | **`-26.63%`** | `[-26.97%, -26.29%]` | `2.774` (`52.3%`) | `3.788` (`71.4%`) | `0.06250` | `30.0%->29.0%` | `-16.00` | `nominal` | [`abba_ffn_down_m512.md`](./abba_ffn_down_m512.md) |
| `ffn_down` | `(2048, 4096, 12288)` | `72.832` | `52.643` | **`1.383x`** | **`-27.68%`** | `[-27.75%, -27.62%]` | `2.830` (`53.4%`) | `3.916` (`73.8%`) | `0.12500` | `29.0%->29.0%` | `-8.00` | `nominal` | [`abba_ffn_down_m2048.md`](./abba_ffn_down_m2048.md) |
| `ffn_down` | `(8192, 4096, 12288)` | `289.637` | `208.755` | **`1.387x`** | **`-27.92%`** | `[-27.96%, -27.87%]` | `2.847` (`53.7%`) | `3.950` (`74.5%`) | `0.12500` | `27.0%->33.0%` | `-48.00` | `nominal` | [`abba_ffn_down_m8192.md`](./abba_ffn_down_m8192.md) |

## 5. Honest Caveats & Next Steps (Stopped Before End-to-End)

- **Dynamic-Range Caveat for `half` TG Path:** The default `tg_dtype="half"` fast path assumes activations and dequantized weights stay within FP16 finite range (`|v| <= 65504`). All real Qwen3.5-9B 4-bit weights (`|w| < 0.8`) and standard transformer activations stay orders of magnitude below `65504`, with 3 extra mantissa bits over `bf16` and FP32 accumulation (`simdgroup_float8x8`). For extreme dynamic-range inputs or `fp32` tensors, `QmmTuneConfig(..., tg_dtype="float")` provides a full-range FP32 TG fallback.
- **Thermal-Gating Limitation:** Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).
- **Hard Stop Before End-to-End:** Per M5 scope, `mlx-lm` was not modified and end-to-end model prefill benchmarks were not executed yet.
