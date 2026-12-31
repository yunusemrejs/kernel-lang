# MLX `mx.fast.metal_kernel` Reference Guide (Contract v0.2, M3)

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

In MLX, `grid` is always specified in **total threads** (not threadgroups), and `threadgroup` specifies threads per threadgroup (up to `1024`; Apple7 SIMDgroup width is `32`). Authors must explicitly guard out-of-bounds threads for odd, non-power-of-two, and sub-threadgroup shapes (`1`, `7`, `15`, `31`, `33`) and manage all SIMDgroup and threadgroup synchronization manually. Multiple outputs are returned as a list matching `output_names`, `output_shapes`, and `output_dtypes`.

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

## 3. Implicit Bindings, Rank-Polymorphic Shapes, and Address Spaces

MLX inspects `source` and injects only the bindings and Metal attributes that are referenced by name:

- **Input/output buffers:** Each `input_names` entry `x` is bound as `const device T* x` (or `const constant T* x` for tiny buffers—never blindly cast input pointers to `const device float4*`, which fails when MLX picks `constant`). Each `output_names` entry `out` is bound as `device T* out`. Multiple outputs (e.g. `["normed", "updated_residual"]`) are indexed independently and returned as a tuple/list.
- **Rank-polymorphic shapes (`x_ndim`, `x_shape`):** Referencing `x_shape` and `x_ndim` injects `const constant int* x_shape` and `const constant int& x_ndim`. With `ensure_row_contiguous=True`, any 1D–4D tensor can be traversed flat (`uint numel = 1u; for (int d = 0; d < x_ndim; ++d) numel *= uint(x_shape[d]);`) or collapsed into `[batch, N]` (`uint N = uint(x_shape[x_ndim - 1]); uint batch = numel / N;`) while preserving `output_shapes=[x.shape]` in Python.
- **Metal builtins & scalars:** `thread_position_in_grid`, `threadgroup_position_in_grid`, `thread_position_in_threadgroup`, `threads_per_threadgroup`, `thread_index_in_simdgroup`, and `simdgroup_index_in_threadgroup`. Pass dynamic scalars (`eps`, `scale`, `offset`) as 1-element `mx.array` inputs (`eps[0]`) to avoid recompilation.

## 4. Math Builtins and Elementwise Operations

Inside `source`, Metal standard math functions are available in the `metal::` namespace:

- **Arithmetic and comparisons:** Standard C++/MSL `+`, `-`, `*`, `/`, `%`, unary `-`, `!`, and comparisons (`<`, `<=`, `==`, `!=`, `>`, `>=`).
- **Math functions:** `metal::exp(x)`, `metal::log(x)`, `metal::sqrt(x)`, `metal::rsqrt(x)`, `metal::tanh(x)`, `metal::max(a, b)`, `metal::min(a, b)`, `metal::fma(a, b, c)`.
- **Conditional select:** `metal::select(when_false, when_true, cond)` — note MSL puts the `false` branch first and `cond` last.
- **Unrolled loads:** Processing 4 elements per thread (`uint base = thread_position_in_grid.x * 4u`) with an unrolled fast path (`if (base + 3u < total)`) plus guarded scalar tail saturates M1 Pro DRAM bandwidth (`200 GB/s` peak) without unsafe address-space casts.

## 5. Threadgroup Reductions, Multi-Pass Row Kernels, and Shared Memory

For last-axis reductions, softmax, and norms over `[..., N]`, launch one threadgroup per outer row with `threadgroup=(tg_x, 1, 1)` where `tg_x` is a multiple of `32` (`32`, `128`, or `256`) and `grid=(batch * tg_x, 1, 1)`:

1. Accumulate in `float` across a coalesced strided loop (`for (uint c = tid; c < N; c += tpg)`) using `0.0f` for sum, `-INFINITY` for max, and `+INFINITY` for min.
2. Reduce within each 32-lane SIMDgroup using `metal::simd_sum(acc)` / `metal::simd_max(acc)` / `metal::simd_min(acc)`.
3. If `num_simds = (tpg + 31u) / 32u > 1u`, store lane-0 partials into `threadgroup float scratch[32]`, call `threadgroup_barrier(metal::mem_flags::mem_threadgroup)`, reduce in `simd_id == 0`, broadcast via `threadgroup float bcast`, and call `threadgroup_barrier` again so every thread reads the row statistic.
4. For softmax/RMSNorm/LayerNorm, every thread cooperatively runs a final `for (uint c = tid; c < N; c += tpg)` write-back loop (optionally caching small rows in `threadgroup float smem[...]` within Apple7's 32 KB limit). For single-scalar outputs (`row_sum`), guard the store with `if (tid == 0u)`.

## 6. Worked Examples

### Rank-Polymorphic Elementwise Activation (`gelu_tanh_approx`)

```metal
uint total = 1u;
for (int d = 0; d < x_ndim; ++d) { total *= uint(x_shape[d]); }
const uint base = thread_position_in_grid.x * 4u;
for (uint u = 0u; u < 4u; ++u) {
    uint idx = base + u;
    if (idx < total) {
        float v = static_cast<float>(x[idx]);
        float y = 0.5f * v * (1.0f + metal::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
        out[idx] = static_cast<T>(y);
    }
}
```

### Rank-Polymorphic Last-Axis Softmax (`softmax_last_axis`)

```metal
const uint N = uint(x_shape[x_ndim - 1]);
uint batch = 1u;
for (int d = 0; d < x_ndim - 1; ++d) { batch *= uint(x_shape[d]); }
const uint row = threadgroup_position_in_grid.x;
if (row >= batch) return;
const uint tid = thread_position_in_threadgroup.x, tpg = threads_per_threadgroup.x;
const uint lane = thread_index_in_simdgroup, sid = simdgroup_index_in_threadgroup;
const uint num_simds = (tpg + 31u) / 32u;
threadgroup float scratch[32];
threadgroup float bcast;
float rmax = -INFINITY;
for (uint c = tid; c < N; c += tpg) { rmax = metal::max(rmax, static_cast<float>(x[row * N + c])); }
rmax = metal::simd_max(rmax);
if (num_simds > 1u) {
    if (lane == 0u) scratch[sid] = rmax;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sid == 0u) {
        float v = metal::simd_max((lane < num_simds) ? scratch[lane] : -INFINITY);
        if (lane == 0u) bcast = v;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    rmax = bcast;
}
float rsum = 0.0f;
for (uint c = tid; c < N; c += tpg) { rsum += metal::exp(static_cast<float>(x[row * N + c]) - rmax); }
rsum = metal::simd_sum(rsum);
if (num_simds > 1u) {
    if (lane == 0u) scratch[sid] = rsum;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sid == 0u) {
        float v = metal::simd_sum((lane < num_simds) ? scratch[lane] : 0.0f);
        if (lane == 0u) bcast = v;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    rsum = bcast;
}
const float inv_s = 1.0f / rsum;
for (uint c = tid; c < N; c += tpg) {
    out[row * N + c] = static_cast<T>(metal::exp(static_cast<float>(x[row * N + c]) - rmax) * inv_s);
}
```

## 7. Common Pitfalls and Verification Checklist

- Never include `kernel void ...` in `source`; pass only the function body, and never assume `grid` counts threadgroups (for row kernels set `grid=(batch * tg_x, 1, 1)`).
- Never cast input pointers to `device T4*` unconditionally (MLX binds small tensors in `constant` address space).
- For multi-output kernels (`output_names=["normed", "updated_residual"]`), pass matching `output_shapes=[x.shape, x.shape]` and `output_dtypes=[x.dtype, x.dtype]` and return the tuple `(outs[0], outs[1])`.
- For causal softmax (`j <= i`), clamp `j > i` to `-INFINITY` (or loop `j <= i`) and write `0.0` for masked positions.
- Verify Contract v0.2 tolerances (`fp32`: `1e-5`, `fp16`: `0.01`, `bf16`: `0.02`) across odd/multi-rank shapes and benchmark with ABBA 95% CIs (`ProcessInfo.thermalState`, `memory_pressure -Q`, `sysctl vm.swapusage`).
