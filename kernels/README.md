# `kernels/` — Native Apple Silicon MLX Baselines

Pinned contract version: `CONTRACT_VERSION = "0.1"` (`lang/contract/v0.1.json`).

All baselines run natively on Apple Silicon Metal GPU (`mx.Device(mx.gpu, 0)`) using **MLX 0.33.0** inside the project `.venv`.

## Baseline Families

| Category | Function(s) | Definition | Supported Dtypes | Notes |
| --- | --- | --- | --- | --- |
| **Elementwise** | `silu_mul(x, y)` | `x * mx.sigmoid(x) * y` | `fp32`, `fp16` | Fused single-pass Metal dispatch via shapeless `mx.compile` |
| **Elementwise** | `gelu(x)` | `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))` | `fp32`, `fp16` | Tanh approximation; fused single-pass Metal dispatch via shapeless `mx.compile` |
| **Reduction** | `row_sum(x)` | `mx.sum(x, axis=-1)` | `fp32`, `fp16` | Accumulates in FP32 for `fp16`/`bf16` via shapeless compiled cast-reduce-cast per contract v0.1 |
| **Reduction** | `row_max(x)` | `mx.max(x, axis=-1)` | `fp32`, `fp16` | Last-axis max reduction |
| **Softmax** | `softmax_last_axis(x)` | `mx.softmax(x, axis=-1)` | `fp32`, `fp16` | Numerically stable last-axis softmax |
| **GEMM** | `gemm(a, b)` | `mx.matmul(a, b)` | `fp32`, `fp16` | Native Metal `simdgroup_matrix` matmul |

## Helpers & Contract Governance

- `kernels.CONTRACT_VERSION`: pinned to `"0.1"`.
- `kernels.load_and_validate_contract(path=None)`: loads `lang/contract/v0.1.json` and validates `version == CONTRACT_VERSION` and required correctness sections.
- `kernels.baselines.make_inputs(*shapes, dtype="fp32", seed=0, scale=1.0, distribution="normal")`: deterministic seeded NumPy RNG -> `mx.array` input generator.
- `kernels.baselines.check_allclose(actual_mx, expected_np, dtype_name, contract, *, reduction_k=None)`: exact contract v0.1 allclose validation (`abs(actual - expected) <= atol + rtol * abs(expected) && isfinite(actual) == isfinite(expected)`), applying the `sqrt(K / 256.0)` `atol` scaling note **only** for `K > 256` `fp16`/`bf16` reductions and GEMM (never relaxing `rtol`).

## Platform & Environment Notes

- **Why MLX instead of PyTorch/MPS:** PyTorch/MPS baselines were skipped because the `torch-2.16.0` macOS arm64 wheel is 125.01 MB compressed (wheel + unpacked install + transitive deps exceeds the 400 MB budget on ~23 GiB free disk); native Apple Silicon MLX 0.33.0 on Metal GPU is used instead.
- **Thermal Gating:** Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

## Verification

```bash
.venv/bin/pytest -v kernels/tests
```
