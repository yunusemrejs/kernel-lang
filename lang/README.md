# `lang/` — kernel-lang Compiler, IR, Diagnostics, MSL Codegen, and CLI

Implements M1–M4 against the frozen Contract `v0.2` (`lang/contract/v0.2.json`, ABI `mlx_metal_kernel`), including rank polymorphism (`[...]`, `[..., N]`, `numel(buf)`, `batch(buf)`), 1D/2D/3D double-buffered threadgroup `shared` memory/tiles, cooperative `for` loops, 2D blocked `simdgroup_matrix` (8x8 MMA) dense GEMM with FP32 accumulation, and autotuning.

## Modules

- `lang/lexer.py` & `lang/parser.py` & `lang/ast.py` — Span-tracking lexer and recursive-descent parser for `.x` elementwise, reduction, tiled, rank-polymorphic, and 2D blocked `simdgroup_matrix` MMA kernels (`parallel (bm, bn) in (tile(0..M, BM), tile(0..N, BN))`, `shared sa: tensor<T>[BM, BK]` / `[2, BM, BK]`, `tile_zeros<f32>`, `tile_load`/`tile_store`, `gemm_tile`, `simdgroup_zeros`, `simdgroup_load`, `simdgroup_mma` / `simdgroup_multiply_accumulate`, `simdgroup_store`).
- `lang/diagnostics.py` — Structured JSON diagnostics (`KLE0001`–`KLE0114`) with exact `file/line/col/end_line/end_col` spans and actionable `fix_hints`, validated against `lang/contract/v0.2.json#/cli_schema/compile_diagnostics` (including `KLE0109` FP32 accumulation enforcement, `KLE0112` Apple7 32 KB threadgroup SRAM enforcement, and `KLE0114` 8x8 simdgroup/tile geometry checks).
- `lang/ir.py`, `lang/ir_m3.py`, `lang/ir_m4.py` — Semantic type/rank/access/FP32-accumulation/SRAM checker and Contract `v0.2` Kernel IR lowering (`ir_schema/kernel_schema`), emitting `tg_alloc`, `tg_barrier`, `tile_load`, `tile_store`, `tile_zeros`, `simdgroup_load`, `simdgroup_mma`, `simdgroup_store`, and `gemm_tile`.
- `lang/codegen_msl.py`, `lang/codegen_m3.py`, `lang/codegen_m4.py` — Body-only MSL codegen targeting `mx.fast.metal_kernel` (4x unrolled elementwise with odd-shape tail guards; 2-level SIMDgroup + threadgroup FP32-accumulated reductions; 2D blocked `simdgroup_matrix` dense GEMM with optional double buffering in 32 KB TG SRAM, L2 panel swizzling, Apple7 `bf16->fp32` TG promotion, and `M=1` split-K matvec fast path).
- `lang/autotuner.py` & `lang/autotuner_m4.py` — Softmax and Apple7 32 KB SRAM-validated dense GEMM autotuners checked against exhaustive grids.
- `lang/cli.py` & `lang/__main__.py` — CLI entrypoints `python -m lang compile k.x` and `python -m lang run k.x --ref ref.py`.

## Usage

```bash
.venv/bin/python -m lang compile kernels/m1/vec_add.x --emit-msl
.venv/bin/python -m lang compile kernels/m4/gemm.x --emit-msl
.venv/bin/python -m lang run kernels/m1/vec_add.x --ref kernels/m1/vec_add_ref.py --dtype fp32 --dtype fp16
.venv/bin/python -m lang run kernels/m4/gemm.x --ref kernels/m4/gemm_ref.py --dtype fp16 --dtype bf16 --skip-bench
```
