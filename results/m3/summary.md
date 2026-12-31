# M3 Checkpoint Summary (`results/m3/`)

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

## Scope Delivered

1. **Tiles & Threadgroup Memory (`lang/lexer.py`, `lang/parser.py`, `lang/ast.py`, `lang/ir.py`, `lang/ir_m3.py`, `lang/codegen_m3.py`, `lang/codegen_msl.py`):**
   - Language constructs: `shared buf: tensor<T>[N];`, `barrier();`, cooperative `for c in 0..N { ... }`, tiled `for t in tile(0..N, TILE) { ... }`, `tile_load(...)`, `tile_store(...)`.
   - Contract v0.2 IR ops emitted & validated: `tg_alloc`, `tg_load`, `tg_store`, `tg_barrier`, `tile_load`, `tile_store`, `for_begin`, `for_end`, with Apple7 32 KB threadgroup SRAM enforcement (`KLE0112`, reserving 256 B for internal reduction scratch) and race-free `_tg_broadcast` separation.
2. **Softmax (`kernels/m3/softmax.x`, `kernels/m3/tiled_softmax.x`, `kernels/m3/softmax_ref.py`):**
   - Both canonical tunable softmax (`softmax.x`, supporting optional 16 KB threadgroup-SRAM single-DRAM-read row caching) and explicit tiled/shared-memory softmax (`tiled_softmax.x`) verified across `fp32`, `fp16`, `bf16` and 11 odd/sub-threadgroup/large shapes.
3. **Autotuner Checked Against Exhaustive Grid (`lang/autotuner.py`, `lang/cli.py:tune`):**
   - Multi-basin bracketed coordinate search with top-K confirmation racing over a 48-config Apple7 search space (`6 tg_size x 4 unroll x 2 tg_cache_elems`), checked against the full shuffled 48-config exhaustive grid and verified via Contract v0.2 25-trial ABBA Student-$t$ 95% CIs.

## Correctness Summary (33/33 Shape/Dtype Checks per Kernel)

| Kernel | TuneConfig | Checks Passed | Max Abs Err (`fp32`) | Max Abs Err (`fp16`) | Max Abs Err (`bf16`) |
| --- | --- | :---: | ---: | ---: | ---: |
| `softmax` (`kernels/m3/softmax.x`) | `tg=128, u=1, cache=0` | `33/33` | `2.980e-08` | `7.629e-06` | `7.629e-06` |
| `softmax` (`kernels/m3/softmax.x`) | `tg=512, u=4, cache=4096` | `33/33` | `2.980e-08` | `3.815e-06` | `7.629e-06` |
| `tiled_softmax` (`kernels/m3/tiled_softmax.x`) | `tg=None, u=4, cache=0` | `33/33` | `2.980e-08` | `7.629e-06` | `3.815e-06` |

## Autotuner vs Exhaustive Grid (48-Config Search Space)

| Dtype | Shape | Evals Used | Default Config | Autotuner Winner | Grid Optimum | Autotuner % of Grid Opt | Gain vs Default (Grid) | Gain vs Default (ABBA 25-Trial, 95% CI) | Report |
| --- | --- | :---: | --- | --- | --- | ---: | ---: | --- | --- |
| `fp32` | `[2048, 4096]` | `17/48` (`35.4%`) | `tg=128, u=1, cache=0` | `tg=1024, u=2, cache=4096` (`#3`) | `tg=512, u=4, cache=4096` | **`95.34%`** | **`14.37%`** (`1.1678x`) | `-16.42%` (`[-18.71%, -14.14%]`, med `1.1953x`) | [`autotuner_grid_fp32.md`](./autotuner_grid_fp32.md) |
| `fp16` | `[4096, 4096]` | `18/48` (`37.5%`) | `tg=128, u=1, cache=0` | `tg=512, u=4, cache=0` (`#2`) | `tg=256, u=8, cache=0` | **`99.76%`** | **`21.19%`** (`1.2690x`) | `-24.23%` (`[-25.31%, -23.15%]`, med `1.3171x`) | [`autotuner_grid_fp16.md`](./autotuner_grid_fp16.md) |

## Native MLX (`mx.softmax`) vs Autotuned `kernel-lang` Softmax & Roofline (`B_peak = 200 GB/s`)

| Kernel | Dtype | Shape | MLX Native Med (ms) | KL Med (ms) | Paired Diff (%) | 95% CI (%) | MLX BFU (%) | KL GB/s (BFU %) | Mem Free % (B->A) | Swap Delta (MB) | Thermal | Report |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | :---: | ---: | :---: | --- |
| `softmax.x` (tuned) | `fp32` | `[2048, 4096]` | `0.3882` | `0.3771` | `-4.6396%` | `[-6.2720%, -3.0071%]` | `86.42%` | `177.93` (`88.96%`) | `59.0%->58.0%` | `0.00` | `nominal` | [`softmax_mlx_vs_tuned_fp32.md`](./softmax_mlx_vs_tuned_fp32.md) |
| `softmax.x` (tuned) | `fp16` | `[4096, 4096]` | `0.3844` | `0.3884` | `0.5240%` | `[-0.6778%, 1.7258%]` | `87.27%` | `172.74` (`86.37%`) | `56.0%->56.0%` | `0.00` | `nominal` | [`softmax_mlx_vs_tuned_fp16.md`](./softmax_mlx_vs_tuned_fp16.md) |
| `tiled_softmax.x` | `fp32` | `[2048, 4096]` | `0.3917` | `0.4478` | `14.6437%` | `[13.1164%, 16.1710%]` | `-` | `149.83` (`74.91%`) | `56.0%->56.0%` | `0.00` | `nominal` | [`tiled_softmax_fp32.md`](./tiled_softmax_fp32.md) |
