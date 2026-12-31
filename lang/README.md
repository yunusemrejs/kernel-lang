# `lang/` — kernel-lang Compiler, IR, Diagnostics, MSL Codegen, and CLI

Implements M1–M3 against the frozen Contract `v0.2` (`lang/contract/v0.2.json`, ABI `mlx_metal_kernel`), including rank polymorphism (`[...]`, `[..., N]`, `numel(buf)`, `batch(buf)`), threadgroup `shared` memory/tiles, cooperative `for` loops, and autotuning.

## Modules

- `lang/lexer.py` & `lang/parser.py` & `lang/ast.py` — Span-tracking lexer and recursive-descent parser for `.x` elementwise, reduction, tiled, and rank-polymorphic kernels.
- `lang/diagnostics.py` — Structured JSON diagnostics (`KLE0001`–`KLE0113`) with exact `file/line/col/end_line/end_col` spans and actionable `fix_hints`, validated against `lang/contract/v0.2.json#/cli_schema/compile_diagnostics`.
- `lang/ir.py` — Semantic type/rank/access/FP32-accumulation checker and Contract `v0.2` Kernel IR lowering (`ir_schema/kernel_schema`).
- `lang/codegen_msl.py` — Body-only MSL codegen targeting `mx.fast.metal_kernel` (4x unrolled elementwise with odd-shape tail guards; 2-level SIMDgroup + threadgroup FP32-accumulated reductions).
- `lang/cli.py` & `lang/__main__.py` — CLI entrypoints `python -m lang compile k.x` and `python -m lang run k.x --ref ref.py`.

## Usage

```bash
.venv/bin/python -m lang compile kernels/m1/vec_add.x --emit-msl
.venv/bin/python -m lang run kernels/m1/vec_add.x --ref kernels/m1/vec_add_ref.py --dtype fp32 --dtype fp16
.venv/bin/python -m lang run kernels/m1/row_sum.x --ref kernels/m1/row_sum_ref.py --dtype fp32 --dtype fp16
```
