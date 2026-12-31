# M1 Checkpoint Summary (`results/m1/`)

> Thermal gating: `ProcessInfo.thermalState` only; GPU-frequency gating via `powermetrics` is unavailable (no passwordless sudo).
>
> **UNVERIFIED NOTICE (fp16 `row_sum`):** The `-85.0545%` (`0.9960 ms` vs `0.1955 ms`) `row_sum` `fp16` benchmark result below is **UNVERIFIED** — its Arm A reference (`kernels/baselines.py:row_sum`) wrapped `fp16` input in a compiled `cast(fp32) -> mx.sum -> cast(fp16)` path rather than native `mx.sum(x, axis=-1)`. Re-run against native MLX `mx.sum` pending.

## Correctness Summary (Contract v0.2 Tolerances: fp32 `1e-5`, fp16 `0.01`, bf16 `0.02`)

- **`vec_add` (T01, elementwise):** `30/30` PASS across `fp32`, `fp16`, `bf16` on shapes `[1], [7], [15], [31], [33], [127], [255], [1000], [1024], [4096]` (`max_abs = 0.000e+00`).
- **`row_sum` (T04, reduction, FP32-accumulated):** `30/30` PASS across `fp32`, `fp16`, `bf16` on shapes `[1,1], [1,7], [3,15], [1,13], [7,31], [5,33], [17,257], [63,129], [512,4096], [1024,4096]` (`max_abs <= 7.153e-07` in fp32, `0.000e+00` in fp16/bf16).

## Benchmark Summary (ABBA, 25 Trials, Student-t 95% CI, Truncated 4 Decimals)

| Kernel | Task | Dtype | Shape | MLX Ref Med (ms) | kernel-lang Med (ms) | Paired Diff (%) | 95% CI (%) | KL GB/s (BFU %) | Swap Delta (MB) | Flagged |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `vec_add` | `T01` | `fp32` | `[16777216]` | `1.0361` | `0.9783` | `-5.5995%` | `[-11.4860%, 0.2869%]` | `205.77` (`102.88%`) | `0.00` | `False` |
| `vec_add` | `T01` | `fp16` | `[16777216]` | `0.6523` | `0.5993` | `-9.9332%` | `[-16.3071%, -3.5594%]` | `167.95` (`83.97%`) | `0.00` | `False` |
| `row_sum` | `T04` | `fp32` | `[4096, 4096]` | `0.4394` | `0.4098` | `-7.8438%` | `[-11.2459%, -4.4417%]` | `163.77` (`81.88%`) | `0.00` | `False` |
| `row_sum` **(UNVERIFIED)** | `T04` | `fp16` | `[4096, 4096]` | `0.9960` | `0.1955` | `-85.0545%` **(UNVERIFIED)** | `[-93.1626%, -76.9464%]` | `171.66` (`85.83%`) | `0.00` | `False` |
