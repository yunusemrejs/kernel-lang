# kernel-lang Reference Specification (Contract v0.2, M3)

This reference defines the `kernel-lang` (`.x`) language used to author Apple Silicon Metal GPU kernels lowered to the frozen `mlx_metal_kernel` ABI (`mx.fast.metal_kernel`, body-only MSL).

## 1. Execution Model and Program Structure

A `.x` file contains one `kernel` declaration with optional generic type parameters, a parameter list of typed tensor buffers and scalars, and a single top-level `parallel` block:

```text
kernel <name><T: float>(
    <param_name>: <in|out|inout> tensor<dtype>[D0, D1, ...],
    <scalar_name>: scalar<dtype>,
) {
    parallel <idx> in 0..<bound> {
        ...
    }
}
```

The compiler automatically lowers `parallel` loops, cooperative inner `for` loops, reductions, and threadgroup tiles into Apple7 Metal kernels with 4x unrolled coalesced loads, out-of-bounds tail guards for odd or non-power-of-two shapes (such as `1`, `7`, `15`, `31`, `33`), and two-level SIMDgroup (`32`-lane) plus threadgroup reductions. Authors do not write manual `thread_position_in_grid`, `simd_sum`, or reduction scratch boilerplate.

## 2. Primitive Types and Precision Rules

`kernel-lang` supports the eight Contract v0.2 primitive types:

| `kernel-lang` | Bit Width | Category | Lowered Metal Type | MLX Dtype |
| --- | --- | --- | --- | --- |
| `f32` | 32 | Float | `float` | `mx.float32` |
| `f16` | 16 | Float | `half` | `mx.float16` |
| `bf16` | 16 | Float | `bfloat16_t` | `mx.bfloat16` |
| `i32` | 32 | Signed int | `int` | `mx.int32` |
| `u32` | 32 | Unsigned int | `uint` | `mx.uint32` |
| `u8` | 8 | Unsigned int | `uchar` | `mx.uint8` |
| `i8` | 8 | Signed int | `char` | `mx.int8` |
| `bool` | 8 | Boolean | `bool` | `mx.bool_` |

Generic kernels declare `<T: float>` (allowing `f32`, `f16`, `bf16`), `<T: int>`, or `<T: any>`. Implicit widening or narrowing is disallowed: always use explicit `cast<target_type>(expr)` (including `cast<f32>(D)` when dividing by a symbolic dimension).

**FP32 Accumulation Rule:** Per Contract v0.2, all `f16` and `bf16` sum reductions must accumulate in `f32` (`reduce_sum<f32>`). Writing `reduce_sum<f16>` or `reduce_sum<bf16>` is rejected at compile time with diagnostic `KLE0109` and a replacement fix hint.

## 3. Parameters, Shapes, Rank Polymorphism, and Indexing

Tensor parameters specify access mode (`in`, `out`, or `inout`), element type, and dimensions using symbolic identifiers (`M`, `N`, `D`), positive integers, or a leading rank-polymorphic wildcard (`...`):

- **Fixed rank (`1` to `4`):** `tensor<T>[N]`, `tensor<T>[M, D]`, `tensor<T>[B, H, S, D]`. Multiple `out` tensors are supported (e.g. `normed` and `updated_residual`). Each dimension inside `[...]` must be an identifier, integer, or leading `...` (bind half-dimensions via a distinct identifier like `HD` in `cos: in tensor<T>[S, HD]`).
- **Rank polymorphism (`[...]` and `[..., N]`):** A leading `...` matches any runtime rank `1..4` (with `len(shape) >= trailing_rank` for `[..., N]`):
  - `x: in tensor<T>[...]` flattens any 1D–4D contiguous tensor to a 1D view indexed as `x[i]` over `0..numel(x)`.
  - `x: in tensor<T>[..., N]` collapses all leading dimensions into one batch extent `batch(x)` and binds trailing `N` from the last axis; index it as `x[r, c]` with `r in 0..batch(x)` and `c in 0..N`.
  - Every `out` buffer with `...` infers its exact runtime leading shape from the rank-polymorphic `in` buffers (`KLE0111` if no input is rank-polymorphic; `KLE0113` for duplicate or non-leading `...`).
- **Safety checks:** Unbound output dims emit `KLE0111`; reading `out` or writing `in` emits `KLE0105`; wrong index count emits `KLE0104`. Scalar parameters (`eps: scalar<f32>`, `offset: scalar<i32>`) are passed without recompilation.

## 4. Statements, Expressions, and Builtin Ops

Inside `parallel`, `for`, or reduction blocks, use SSA `let` bindings, `if`/`else` guards, and indexed output assignments:

- **Arithmetic and comparisons:** `+`, `-`, `*`, `/`, `%` (integers only), unary `-`, `!`, and `==`, `!=`, `<`, `<=`, `>`, `>=` (returning `bool`).
- **Explicit casts:** `cast<f32>(x)`, `cast<T>(acc)`.
- **Unary float builtins:** `exp(x)`, `log(x)`, `sqrt(x)`, `rsqrt(x)`, `silu(x)`, `gelu(x)` (tanh approximation), `tanh(x)`.
- **Binary, ternary, and shape builtins:** `max(a, b)`, `min(a, b)`, `fma(a, b, c)`, `select(cond, when_true, when_false)`, `numel(buf)`, `batch(buf)`.

All operands of binary operators and multi-argument builtins must share an identical type (`KLE0106`). Every declared `out` buffer must be assigned at least once (`KLE0110`).

## 5. Parallel Loops, Reductions, Cooperative `for`, and Tiles

Elementwise kernels iterate over 1D–4D coordinate domains (including rank-polymorphic `0..numel(x)`):

```text
parallel i in 0..numel(x) { ... }
parallel (b, h, s, k) in (0..B, 0..H, 0..S, 0..HD) { ... }
```

Threadgroup-cooperative kernels combine an outer `parallel` domain over rows/slices with `reduce_sum`/`reduce_max`/`reduce_min`, cooperative `for c in 0..N` loops, and optional `shared` threadgroup memory (`shared buf: tensor<f32>[256];`, `barrier();`, `for t in tile(0..N, 256)`, `tile_load`, `tile_store`):

```text
reduce_sum<f32>(c in 0..N) { <optional let stmts> <yield_expr> }
reduce_max<f32>(j in 0..(i + 1)) { <yield_expr> }
for c in 0..N { out[r, c] = ...; }
```

Each outer coordinate maps to one Metal threadgroup (`32`, `128`, or `256` threads). Reductions accumulate in four unrolled registers, reduce via `metal::simd_sum` / `simd_max` / `simd_min` plus threadgroup scratch, and broadcast to every thread so subsequent `for c in 0..N` loops normalize and write coalesced outputs across all threads. Identity values (`0.0f`, `-INFINITY`, `+INFINITY`) are inserted automatically.

For memory-bound row kernels such as softmax, RMSNorm, and LayerNorm, keeping all row passes inside a single `parallel` block avoids materializing intermediate tensors in device memory. When rows fit within Apple7 threadgroup SRAM, the compiler can automatically cache row values on chip or authors can manage explicit threadgroup buffers with `shared` declarations and `barrier()` synchronization while keeping the kernel source portable across `f32`, `f16`, and `bf16`.

## 6. Worked Examples

### Rank-Polymorphic Elementwise Activation (`gelu_tanh_approx`)

```text
kernel gelu_tanh_approx<T: float>(
    x: in tensor<T>[...],
    out: out tensor<T>[...],
) {
    parallel i in 0..numel(x) {
        let v = cast<f32>(x[i]);
        out[i] = cast<T>(gelu(v));
    }
}
```

### Rank-Polymorphic Last-Axis Softmax (`softmax_last_axis`)

```text
kernel softmax_last_axis<T: float>(
    x: in tensor<T>[..., N],
    out: out tensor<T>[..., N],
) {
    parallel r in 0..batch(x) {
        let m = reduce_max<f32>(c in 0..N) { cast<f32>(x[r, c]) };
        let s = reduce_sum<f32>(c in 0..N) { exp(cast<f32>(x[r, c]) - m) };
        let inv_s = 1.0 / s;
        for c in 0..N {
            out[r, c] = cast<T>(exp(cast<f32>(x[r, c]) - m) * inv_s);
        }
    }
}
```

### Fused Reduction With Scalar Parameter (`row_l2_norm`)

```text
kernel row_l2_norm<T: float>(
    x: in tensor<T>[M, N],
    eps: scalar<f32>,
    out: out tensor<T>[M],
) {
    parallel r in 0..M {
        let sum_sq = reduce_sum<f32>(c in 0..N) {
            let v = cast<f32>(x[r, c]);
            v * v
        };
        out[r] = cast<T>(sqrt(sum_sq + eps));
    }
}
```

### Multi-Output Norms, Causal Masking, and 4D Indexing

Kernels can declare multiple output buffers (for example, `normed` and `updated_residual`) and assign to both inside a cooperative loop after computing FP32 row statistics with `reduce_sum<f32>`. For 4D rotary embeddings with frequency tables `cos` and `sin` of shape `[S, HD]`, launch a 4D `parallel` loop over `(B, H, S, HD)` and write both paired coordinates (`k` and `k + HD`, or `2 * k` and `2 * k + 1`) from the same thread. For causal masking over `[BH, S, S]`, iterate over `(BH, S)` and bound reductions to `j in 0..(i + 1)` so upper-triangular entries are skipped cleanly without needing `-INFINITY` literals.

## 7. Diagnostics and Verification Checklist

Compiler failures emit structured JSON (`KLE0001`–`KLE0113`) with exact source spans and actionable fix hints:

- `KLE0106`: type mismatch (missing explicit casts, including `cast<f32>(D)` when dividing by a dimension).
- `KLE0109`: non-`f32` sum accumulator in `reduce_sum`.
- `KLE0104` / `KLE0113`: index rank mismatch, duplicate or non-leading wildcard, or `batch()` on a fixed-rank buffer.
- `KLE0105` / `KLE0111` / `KLE0112`: access violation, unbound output shape, or Apple7 32 KB shared-memory overflow.
- Verify with `python -m lang run k.x --ref ref.py` across odd and multi-rank shapes using Contract v0.2 tolerances (`fp32`: `1e-5`, `fp16`: `0.01`, `bf16`: `0.02`) and ABBA 95% CIs (`ProcessInfo.thermalState`, `memory_pressure -Q`, `sysctl vm.swapusage`).
