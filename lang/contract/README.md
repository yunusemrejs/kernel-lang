# kernel-lang Contract (`v0.2` active, `v0.1` preserved)

Versioned interface contracts between the kernel-lang compiler/IR, Metal codegen ABI, CLI tooling, and the benchmark/evaluation harness. Per our versioning invariant, `lang/contract/v0.1.json` is never modified in place; schema changes ship as a new versioned contract file.

## Versions

- **`lang/contract/v0.2.json` (active — pinned by `harness/`, `kernels/`, `model/`)**:
  - Extends `cli_schema.benchmark_result` with a mandatory `memory_report` section (`memory_pressure_free_pct_before/after`, `memory_pressure_level_before/after`, `swap_total/used/free_mb_before/after`, `swap_delta_mb`, `swap_growth_threshold_mb`, `discard_on_critical_memory_pressure`, `discarded_swap_runs`, `heavy_processes`) and per-trial raw swap/pressure fields in `abba_trials`.
  - Freezes `codegen_abi.frozen_target` to **`"mlx_metal_kernel"`** (`mx.fast.metal_kernel` body-only MSL) targeting `quantized_matmul_4bit_affine_prefill_gemm`, backed by M0 Apple M1 Pro profiling in `results/m0/target.md` and `results/m0/target_profile.json`. (`ggml_metal_shim` remains documented as a non-frozen reference target.)
- **`lang/contract/v0.1.json` (frozen historical Day-1 baseline — untouched)**:
  - Original M0 Run-1 contract with `codegen_abi.frozen_target = "pending_m0_profile"` and `thermal_report`-only benchmark schema.

## Core Sections (`v0.2.json`)

1. **Kernel IR Schema (`ir_schema`)**: 8 primitive types (`f32`, `f16`, `bf16`, `i32`, `u32`, `u8`, `i8`, `bool`), launch signature (`params`, `buffers`, `scalars`, `grid`, `threadgroup`, `body`), and 58 structured ops across 10 families (elementwise, reductions, threadgroup memory, tiles, online softmax, `simdgroup_matrix` GEMM, int/bitwise, packed loads, group scales/biases, MoE gather/routing).
2. **CLI JSON Schemas (`cli_schema`)**: `compile_diagnostics` and `benchmark_result` (ABBA interleaving, `thermal_report` disclosing `ProcessInfo.thermalState`-only gating / unavailable `powermetrics` without sudo, mandatory `memory_report`, full-precision stats, pass/fail criteria).
3. **Codegen ABI (`codegen_abi`)**: Frozen to `mlx_metal_kernel` (body-only MSL for `mx.fast.metal_kernel`).
4. **Correctness Tolerances & Fixed Test Shapes (`correctness`)**: `fp32`/`f32` (`rtol=1e-5, atol=1e-5`), `fp16`/`f16` (`rtol=1e-2, atol=1e-2`), `bf16` (`rtol=2e-2, atol=2e-2`), FP32 accumulation rule for reductions/GEMMs, and odd/non-power-of-2/sub-threadgroup shapes across 1D/2D/3D/GEMM.
