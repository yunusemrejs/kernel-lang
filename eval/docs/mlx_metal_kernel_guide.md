# MLX `mx.fast.metal_kernel` Reference Guide (Contract v0.2)

This reference defines how to author raw Apple Silicon Metal Shading Language (MSL) kernels directly for MLX using `mx.fast.metal_kernel` under the frozen `mlx_metal_kernel` ABI (`body_only` source mode).

## 1. Execution Model and API Structure

`mx.fast.metal_kernel` generates the Metal function signature automatically from `input_names`, `output_names`, and `template` arguments. The author supplies only the function body string (`source`) plus optional helper declarations (`header`):

```python
kernel = mx.fast.metal_kernel(
    name="my_kernel",
    input_names=["a", "b"],
    output_names=["out"],
    source=body_msl,
    header="",
    ensure_row_contiguous=True,
)
outputs = kernel(
    inputs=[a, b],
    template=[("T", a.dtype)],
    grid=(grid_x, 1, 1),
    threadgroup=(tg_x, 1, 1),
    output_shapes=[a.shape],
    output_dtypes=[a.dtype],
)
```

In MLX, `grid` is always specified in **total threads** (not threadgroups), and `threadgroup` specifies threads per threadgroup (up to `1024`; Apple7 SIMDgroup width is `32`). Authors must explicitly guard out-of-bounds threads for odd, non-power-of-two, and sub-threadgroup shapes (`1`, `7`, `15`, `31`, `33`) and manage all SIMDgroup and threadgroup synchronization manually.

## 2. Primitive Types and Precision Rules

MLX maps Python dtypes to MSL types when generating buffer bindings and instantiating `template=[("T", dtype)]`:

| Contract Dtype | Bit Width | Category | MLX Metal Type | MLX Dtype |
| --- | --- | --- | --- | --- |
| `f32` | 32 | Float | `float` | `mx.float32` |
| `f16` | 16 | Float | `half` | `mx.float16` |
| `bf16` | 16 | Float | `bfloat16_t` | `mx.bfloat16` |
| `i32` | 32 | Signed int | `int` | `mx.int32` |
| `u32` | 32 | Unsigned int | `uint` | `mx.uint32` |
| `u8` | 8 | Unsigned int | `uchar` | `mx.uint8` |
| `i8` | 8 | Signed int | `char` | `mx.int8` |
| `bool` | 8 | Boolean | `bool` | `mx.bool_` |

Note that MLX defines bfloat16 as `bfloat16_t` (using `template=[("T", mx.bfloat16)]` binds `T` safely across `float`, `half`, and `bfloat16_t`). Cast explicitly with `static_cast<float>(x)` and `static_cast<T>(acc)`.

**FP32 Accumulation Rule:** Per Contract v0.2, all `fp16` and `bf16` reductions, norms, softmax, and GEMM kernels must accumulate in `float` (`fp32`) before casting back to `T` at output store time.

## 3. Implicit Bindings, Shapes, and Address Spaces

MLX inspects `source` and injects only the bindings and Metal attributes that are referenced by name:

- **Input/output buffers:** Each `input_names` entry `x` is bound as `const device T* x` (or `const constant T* x` for very small tensors—do not blindly cast input pointers to `const device float4*`, which fails compilation when MLX picks `constant`). Each `output_names` entry `out` is bound as `device T* out`.
- **Shape metadata:** Referencing `x_shape` or `x_ndim` injects `const constant int* x_shape` and `const constant int& x_ndim`. With `ensure_row_contiguous=True`, index 2D buffers as `x[r * N + c]`.
- **Metal builtins:** `thread_position_in_grid`, `threadgroup_position_in_grid`, `thread_position_in_threadgroup`, `threads_per_threadgroup`, `threadgroups_per_grid`, `thread_index_in_simdgroup`, and `simdgroup_index_in_threadgroup`.
- **Scalars:** Pass dynamic scalars as 1-element `mx.array` inputs (`eps[0]`) or compile-time `template=[("K", int_val)]` constants.

## 4. Math Builtins and Elementwise Operations

Inside `source`, Metal standard math functions are available in the `metal::` namespace:

- **Arithmetic and comparisons:** Standard C++/MSL `+`, `-`, `*`, `/`, `%`, unary `-`, `!`, and comparisons (`<`, `<=`, `==`, `!=`, `>`, `>=`).
- **Math functions:** `metal::exp(x)`, `metal::log(x)`, `metal::sqrt(x)`, `metal::rsqrt(x)`, `metal::tanh(x)`, `metal::max(a, b)`, `metal::min(a, b)`, `metal::fma(a, b, c)`.
- **Conditional select:** `metal::select(when_false, when_true, cond)` — note MSL puts the `false` branch first and `cond` last.
- **Unrolled loads:** Processing 4 elements per thread (`uint base = thread_position_in_grid.x * 4u`) with an unrolled fast path (`if (base + 3u < N)`) plus guarded scalar tail improves DRAM bandwidth utilization on M1 Pro (`200 GB/s` peak) without unsafe address-space casts.

## 5. Threadgroup Reductions on Apple Silicon

For last-axis reductions over `[M, N]`, launch one threadgroup per row with `threadgroup=(tg_x, 1, 1)` where `tg_x` is a multiple of `32` (`32`, `128`, or `256`) and `grid=(M * tg_x, 1, 1)`:

1. Accumulate in `float` across a coalesced strided loop (`for (uint c = tid; c < N; c += tpg)`) using `0.0f` for sum, `-INFINITY` for max, and `+INFINITY` for min.
2. Reduce within each 32-lane SIMDgroup using `metal::simd_sum(acc)` / `metal::simd_max(acc)` / `metal::simd_min(acc)`.
3. If `num_simds = (tpg + 31u) / 32u > 1u`, store lane-0 partials into `threadgroup float scratch[32]`, call `threadgroup_barrier(metal::mem_flags::mem_threadgroup)`, and reduce the first `num_simds` entries in `simd_id == 0`.
4. Guard the final output write with `if (tid == 0u) { out[row] = static_cast<T>(val); }`.

## 6. Worked Examples

### Elementwise Vector Addition (`vec_add`)

```metal
const uint N = uint(a_shape[0]);
const uint base = thread_position_in_grid.x * 4u;
if (base + 3u < N) {
    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        out[base + u] = a[base + u] + b[base + u];
    }
} else {
    for (uint u = 0u; u < 4u; ++u) {
        if (base + u < N) { out[base + u] = a[base + u] + b[base + u]; }
    }
}
```

### Fused Elementwise Activation (`fused_silu_mul`)

```metal
const uint total = uint(gate_shape[0]) * uint(gate_shape[1]);
const uint idx = thread_position_in_grid.x;
if (idx < total) {
    float g = static_cast<float>(gate[idx]);
    float u = static_cast<float>(up[idx]);
    float silu = g / (1.0f + metal::exp(-g));
    out[idx] = static_cast<T>(silu * u);
}
```

### Last-Axis FP32-Accumulated Reduction (`row_sum`)

```metal
const uint M = uint(x_shape[0]), N = uint(x_shape[1]);
const uint row = threadgroup_position_in_grid.x;
if (row >= M) return;
const uint tid = thread_position_in_threadgroup.x;
const uint tpg = threads_per_threadgroup.x;
const uint lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
threadgroup float scratch[32];
float acc = 0.0f;
for (uint c = tid; c < N; c += tpg) { acc += static_cast<float>(x[row * N + c]); }
acc = metal::simd_sum(acc);
const uint num_simds = (tpg + 31u) / 32u;
if (num_simds > 1u) {
    if (lane == 0u) scratch[sid] = acc;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sid == 0u) {
        float v = (lane < num_simds) ? scratch[lane] : 0.0f;
        v = metal::simd_sum(v);
        if (lane == 0u) scratch[0] = v;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    acc = scratch[0];
}
if (tid == 0u) out[row] = static_cast<T>(acc);
```

## 7. Common Pitfalls and Verification Checklist

- Never include `kernel void ...` in `source`; pass only the function body, and pass `verbose=True` when debugging generated signatures.
- Never assume `grid` is measured in threadgroups; for reductions, multiply outer rows by `tg_x`.
- Never cast `input` pointers to `device T4*` unconditionally (MLX uses `constant` address space for tiny buffers such as shape `[1]` or `[7]`).
- Verify `fp32` (`1e-5`), `fp16` (`0.01`), and `bf16` (`0.02`) tolerances across odd shapes (`1`, `7`, `15`, `31`, `33`, ...) and benchmark with ABBA Student-t 95% CIs.
