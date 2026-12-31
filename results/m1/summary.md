# M1 Checkpoint Summary (`results/m1/`)

> Thermal gating: `ProcessInfo.thermalState` only; GPU-frequency gating via `powermetrics` is unavailable (no passwordless sudo).

## What Changed (Baseline Correction for `row_sum` fp16/bf16)

1. **Old fp16 `row_sum` (`-85.0545%`) marked UNVERIFIED / superseded:** The previous `results/m1/row_sum_fp16.md` (`0.9960 ms` vs `0.1955 ms`) did not benchmark native MLX `mx.sum(x, axis=-1)`. `kernels/baselines.py:row_sum` routed `fp16`/`bf16` through `mx.compile(lambda x: mx.sum(x.astype(mx.float32), axis=-1).astype(x.dtype), shapeless=True)`, which does not fuse the cast into the Metal reduction kernel in MLX 0.33.0 and instead materializes a full `[4096, 4096]` FP32 intermediate in DRAM. The old files (`row_sum_fp16.md`, `row_sum_fp16.json`) are kept and labeled UNVERIFIED / superseded.
2. **Empirically verified MLX 0.33.0 `mx.sum` behavior ([`mlx_sum_accumulation_probe.json`](./mlx_sum_accumulation_probe.json)):**
   - **Output dtype:** `mx.sum(x, axis=-1)` preserves input dtype (`fp16 -> float16`, `bf16 -> bfloat16`, `fp32 -> float32`).
   - **Internal accumulation:** MLX 0.33.0 accumulates **`fp16` in `float16`** and **`bf16` in `bfloat16`** (NOT `float32`):
     - `fp16` `[40000.0, 40000.0, -40000.0, 0...]` (exact `40000.0`) returns **`inf`** for `K = 4, 64, 4096`.
     - `fp16` `[500.0]*200 + [-500.0]*190` at `K = 4096` (exact `5000.0`, intermediate `100000 > 65504`) returns **`nan`**.
     - `fp16` `[2048.0] + [0.25]*4095` (exact `3071.75`) returns `3070.0` (FP32-acc ref returns `3072.0`).
     - `bf16` `[256.0] + [0.5]*8` (exact `260.0`) returns **`258.0`** on 1D `[9]` (all-reduce) and **`256.0`** on 2D `[1, 9]` (`axis=-1` row-reduce; bf16 ULP at `256` is `2.0`; FP32-acc ref returns `260.0`).
     - `bf16` `[2048.0] + [1.0]*31` (exact `2079.0`) returns **`2080.0`** on 1D `[32]` (all-reduce, matching FP32-acc ref `2080.0`) and **`2048.0`** on 2D `[1, 32]` (`axis=-1` row-reduce; bf16 ULP at `2048` is `16.0`).
     - `bf16` `K = 4096` blocks `[256.0, 0.5*31]*128` (exact `34752.0`) returns **`34560.0`** (FP32-acc ref returns `34816.0`).
     - Random unscaled `N(0, 1)` `(2048, 4096)`: native `mx.sum` **fails** Contract v0.2 tolerance (`fp16` `max_abs = 2.404e-01`; `bf16` `max_abs = 7.660e-01`), while FP32-accumulated `row_sum_fp32_acc` passes (`6.233e-02` / `4.991e-01`).
3. **Separation of Performance Baseline vs Correctness Reference:**
   - **Performance baseline (`mlx_native`):** What MLX 0.33.0 actually ships — raw `mx.sum(x, axis=-1)` with no cast wrapper (`kernels/baselines.py:row_sum`). The old compiled cast-reduce-cast path is kept separately as `kernels/baselines.py:row_sum_fp32_acc` (never labeled `mlx_native`).
   - **Correctness reference:** Contract v0.2 requires `fp16`/`bf16` reductions to accumulate in `fp32`. `kernels/m1/row_sum_ref.py:correctness_reference` therefore checks `kernel-lang`'s `row_sum.x` (which accumulates in FP32 in registers) against the FP32-accumulated reference `mx.sum(x.astype(mx.float32), axis=-1).astype(x.dtype)`.

## Correctness Summary (Contract v0.2 Tolerances: fp32 `1e-5`, fp16 `0.01`, bf16 `0.02`)

- **`vec_add` (T01, elementwise):** `30/30` PASS across `fp32`, `fp16`, `bf16` on shapes `[1], [7], [15], [31], [33], [127], [255], [1000], [1024], [4096]` (`max_abs = 0.000e+00`, ref: native `a + b`).
- **`row_sum` (T04, reduction, FP32-accumulated):** `30/30` PASS across `fp32`, `fp16`, `bf16` on shapes `[1,1], [1,7], [3,15], [1,13], [7,31], [5,33], [17,257], [63,129], [512,4096], [1024,4096]` (`max_abs <= 7.153e-07` in fp32, `0.000e+00` in fp16/bf16 vs FP32-accumulated reference `row_sum_fp32_acc`).

## Benchmark Summary (ABBA, 25 Trials, Student-t 95% CI, Truncated 4 Decimals)

All Arm A (`mlx_native`) baselines below execute native MLX ops with no extra cast wrappers.

| Kernel | Task | Dtype | Shape | MLX Native Med (ms) | kernel-lang Med (ms) | Paired Diff Mean (%) | 95% CI (%) | MLX GB/s (BFU %) | KL GB/s (BFU %) | Mem Free % (B→A) | Swap Delta (MB) | Flagged | Report |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | :---: | ---: | :---: | --- |
| `vec_add` | `T01` | `fp32` | `[16777216]` | `1.0361` | `0.9783` | `-5.5995%` | `[-11.4860%, 0.2869%]` | `194.30` (`97.15%`) | `205.77` (`102.88%`) | `69%→65%` | `0.00` | `False` | [`vec_add_fp32.md`](./vec_add_fp32.md) |
| `vec_add` | `T01` | `fp16` | `[16777216]` | `0.6523` | `0.5993` | `-9.9332%` | `[-16.3071%, -3.5594%]` | `154.29` (`77.14%`) | `167.95` (`83.97%`) | `70%→66%` | `0.00` | `False` | [`vec_add_fp16.md`](./vec_add_fp16.md) |
| `row_sum` | `T04` | `fp32` | `[4096, 4096]` | `0.4394` | `0.4098` | `-7.8438%` | `[-11.2459%, -4.4417%]` | `152.75` (`76.37%`) | `163.77` (`81.88%`) | `70%→68%` | `0.00` | `False` | [`row_sum_fp32.md`](./row_sum_fp32.md) |
| `row_sum` | `T04` | `fp16` | `[4096, 4096]` | `0.2621` | `0.1937` | `-29.6272%` *(med `-25.9538%`)* | `[-35.3187%, -23.9357%]` | `128.02` (`64.01%`) | `173.25` (`86.62%`) | `64%→63%` | `0.00` | `False` | [`row_sum_fp16_native.md`](./row_sum_fp16_native.md) |
| `row_sum` | `T04` | `bf16` | `[4096, 4096]` | `0.3389` | `0.1978` | `-43.1244%` *(med `-41.6368%`)* | `[-46.9077%, -39.3410%]` | `99.00` (`49.50%`) | `169.62` (`84.81%`) | `65%→65%` | `0.00` | `False` | [`row_sum_bf16_native.md`](./row_sum_bf16_native.md) |

*(Note: `kernel-lang` `row_sum` achieves `86.62%` BFU in `fp16` and `84.81%` BFU in `bf16` while accumulating in FP32 in registers, whereas native `mx.sum` accumulates in `fp16`/`bf16` at `64.01%`/`49.50%` BFU.)*

### Superseded / UNVERIFIED Entries (Retained for Audit Trail)

| Kernel | Task | Dtype | Shape | Old Cast-Wrapped Ref Med (ms) | kernel-lang Med (ms) | Old Paired Diff (%) | Status | Report |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `row_sum` | `T04` | `fp16` | `[4096, 4096]` | `0.9960` | `0.1955` | `-85.0545%` | **UNVERIFIED / SUPERSEDED** (Arm A used compiled fp32 cast wrapper, not native `mx.sum`) | [`row_sum_fp16.md`](./row_sum_fp16.md) |
