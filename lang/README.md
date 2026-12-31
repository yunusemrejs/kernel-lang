# `lang/` — kernel-lang Compiler, IR, Diagnostics, MSL Codegen, and CLI

Implements M1–M5 against the frozen Contract `v0.2` (`lang/contract/v0.2.json`, ABI `mlx_metal_kernel`), including rank polymorphism (`[...]`, `[..., N]`, `numel(buf)`, `batch(buf)`), 1D/2D/3D double-buffered threadgroup `shared` memory/tiles, cooperative `for` loops, 2D blocked `simdgroup_matrix` (8x8 MMA) dense GEMM with FP32 accumulation, bitwise operators (`&`, `|`, `^`, `<<`, `>>`, `~`), unsigned integer types (`u32`, `u16`, `u8`), nibble unpack & affine dequant primitives (`unpack_u4`, `unpack_bits`, `dequant_affine`, `tile_dequant_q4`), 4-bit affine quantized matmul (`kernels/m5/qmm_4bit_affine.x`), and autotuning.

## Modules

- `lang/lexer.py` & `lang/parser.py` & `lang/ast.py` — Span-tracking lexer and recursive-descent parser for `.x` elementwise, reduction, tiled, rank-polymorphic, bitwise/nibble-unpack, 2D blocked `simdgroup_matrix` MMA, and 4-bit affine QMM kernels (`&`, `|`, `^`, `<<`, `>>`, `~`, hex literals `0x...`, `u32`/`u16`/`u8`, `unpack_u4`, `unpack_bits`, `dequant_affine`, `popcount`, `tile_dequant_q4`, `gemm_tile`, `simdgroup_*`).
- `lang/diagnostics.py` — Structured JSON diagnostics (`KLE0001`–`KLE0114`) with exact `file/line/col/end_line/end_col` spans and actionable `fix_hints`, validated against `lang/contract/v0.2.json#/cli_schema/compile_diagnostics` (including `KLE0109` FP32 accumulation enforcement, `KLE0112` Apple7 32 KB threadgroup SRAM enforcement, and `KLE0114` 8x8 simdgroup/tile geometry checks).
- `lang/ir.py`, `lang/ir_m3.py`, `lang/ir_m4.py`, `lang/ir_m5.py` — Semantic type/rank/access/FP32-accumulation/SRAM checker and Contract `v0.2` Kernel IR lowering (`ir_schema/kernel_schema`), emitting `tg_alloc`, `tg_barrier`, `tile_load`, `tile_store`, `tile_zeros`, `simdgroup_load`, `simdgroup_mma`, `simdgroup_store`, `gemm_tile`, `bit_and`/`bit_or`/`bit_xor`/`bit_not`/`shl`/`shr_u`/`shr_s`/`popcount`, `packed_load_u4`, `group_scale_load`, `group_bias_load`, `unpack_bits`, and `dequant_affine`.
- `lang/codegen_msl.py`, `lang/codegen_m3.py`, `lang/codegen_m4.py`, `lang/codegen_m5.py` — Body-only MSL codegen targeting `mx.fast.metal_kernel` (4x unrolled elementwise with odd-shape tail guards; 2-level SIMDgroup + threadgroup FP32-accumulated reductions; 2D blocked `simdgroup_matrix` dense GEMM; and Apple7 4-bit affine quantized matmul with register-prefetched vectorized `uint2` weight loads, 16-bit `ushort2` nibble unpack, transposed `Sb`, `simdgroup_half8x8 -> simdgroup_float8x8` FP32 accumulation, and exact OOB-masked fallback).
- `lang/autotuner.py` & `lang/autotuner_m4.py` — Softmax and Apple7 32 KB SRAM-validated dense GEMM autotuners checked against exhaustive grids.
- `lang/cli.py` & `lang/__main__.py` — CLI entrypoints `python -m lang compile k.x` and `python -m lang run k.x --ref ref.py`.

## Usage

```bash
.venv/bin/python -m lang compile kernels/m1/vec_add.x --emit-msl
.venv/bin/python -m lang compile kernels/m4/gemm.x --emit-msl
.venv/bin/python -m lang run kernels/m1/vec_add.x --ref kernels/m1/vec_add_ref.py --dtype fp32 --dtype fp16
.venv/bin/python -m lang run kernels/m4/gemm.x --ref kernels/m4/gemm_ref.py --dtype fp16 --dtype bf16 --skip-bench
```
