# kernel-lang Contract (`v0.1`)

`lang/contract/v0.1.json` is the frozen Day-1 interface contract between the kernel-lang compiler/IR, dual Metal codegen backends, CLI tooling, and the benchmark/evaluation harness.

## Sections

1. **Kernel IR Schema (`ir_schema`)**
   - **Types (`8`)**: `f32`, `f16`, `bf16`, `i32`, `u32`, `u8`, `i8`, `bool` with explicit bit widths, byte sizes, Metal type mappings (`float`, `half`, `bfloat`, `int`, `uint`, `uchar`, `char`, `bool`), and MLX/NumPy dtypes.
   - **Launch Signature (`kernel_schema`)**: `params`, `buffers` (address space, access mode, rank), `scalars`, `grid` (`threads` or `threadgroups`), `threadgroup` (max 1024 threads, 32-lane simdgroup), and ordered SSA `body`.
   - **Ops (`58` across `10` families)**:
     - `elementwise` (17): `add`, `sub`, `mul`, `div`, `neg`, `exp`, `log`, `sqrt`, `rsqrt`, `silu`, `gelu`, `tanh`, `max`, `min`, `select`, `cast`, `fma`
     - `reductions` (6): `reduce_sum`, `reduce_max`, `reduce_min`, `simd_sum`, `simd_max`, `threadgroup_reduce`
     - `threadgroup_memory` (4): `tg_alloc`, `tg_load`, `tg_store`, `tg_barrier`
     - `tiles` (4): `tile_load`, `tile_store`, `tile_view`, `tile_zeros`
     - `softmax` (3): `online_softmax_update`, `online_softmax_finalize`, `softmax`
     - `gemm` (4): `simdgroup_load`, `simdgroup_store`, `simdgroup_mma`, `gemm_tile`
     - `int_bitwise` (9): `bit_and`, `bit_or`, `bit_xor`, `shl`, `shr_u`, `shr_s`, `popcount`, `int_div`, `int_rem`
     - `packed_loads` (4): `packed_load_u4`, `packed_load_u8`, `unpack_bits`, `dequant_affine`
     - `group_scales_biases` (3): `group_scale_load`, `group_bias_load`, `apply_group_affine`
     - `moe_gather_routing` (4): `topk_route`, `moe_gather`, `moe_scatter_add`, `index_select`

2. **CLI JSON Schemas (`cli_schema`)**
   - `compile_diagnostics`: structured errors/warnings/notes with `severity`, `code` (`KL[EWN]####`), `message`, 1-indexed `span`, and `fix_hints` (plain strings or span-anchored replacements).
   - `benchmark_result`: ABBA interleaved benchmark output with `git_commit`, `versions`, `machine`, `thermal_report` (explicitly disclosing `ProcessInfo.thermalState`-only gating because `powermetrics` requires sudo, plus `discarded_throttled_runs`), `config`, `arms`, `stats` (`median`, `mean`, `stddev`, `ci_95_low`, `ci_95_high`, `pct_diff`, `ci_method`), `pass`, and `pass_criteria`.

3. **Codegen ABI (`codegen_abi`)**
   - `frozen_target`: `"pending_m0_profile"` until M0 dispatch/throughput profiling completes.
   - Defines both targets:
     - `mlx_metal_kernel`: body-only MSL template for `mx.fast.metal_kernel`.
     - `ggml_metal_shim`: full `kernel void kl_<name>(...)` signature plus 16-byte aligned C/MSL args struct shim for `ggml-metal`.

4. **Correctness Tolerances & Fixed Test Shapes (`correctness`)**
   - Base tolerances: `fp32`/`f32` (`rtol=1e-5, atol=1e-5`), `fp16`/`f16` (`rtol=1e-2, atol=1e-2`), `bf16` (`rtol=2e-2, atol=2e-2`). FP32 accumulation is required for fp16/bf16 reductions and GEMMs.
   - Fixed shape matrix includes odd, non-power-of-2, and smaller-than-threadgroup sizes across `1d`, `2d`, `3d`, and `gemm_mnk` (including `[1, 4096, 4096]` decode matvec).
