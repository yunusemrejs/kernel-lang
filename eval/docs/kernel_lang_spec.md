# kernel-lang Reference Specification (Contract v0.2)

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

The compiler automatically lowers `parallel` loops and reduction expressions into Apple7 Metal kernels with 4x unrolled coalesced loads, out-of-bounds tail guards for odd or non-power-of-two shapes (such as `1`, `7`, `15`, `31`, `33`), and two-level SIMDgroup (`32`-lane) plus threadgroup reductions. Authors do not write manual `thread_position_in_grid`, `threadgroup_barrier`, or scratch buffer boilerplate.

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

Generic kernels declare `<T: float>` (allowing `f32`, `f16`, `bf16`), `<T: int>`, or `<T: any>`. Implicit widening or narrowing is disallowed: always use explicit `cast<target_type>(expr)`.

**FP32 Accumulation Rule:** Per Contract v0.2, all `f16` and `bf16` sum reductions must accumulate in `f32` (`reduce_sum<f32>`). Writing `reduce_sum<f16>` or `reduce_sum<bf16>` is rejected at compile time with diagnostic `KLE0109` and a replacement fix hint.

## 3. Parameters, Shapes, and Indexing

Tensor parameters specify access mode (`in`, `out`, or `inout`), element type, and rank `1` to `4` dimensions using symbolic names (`M`, `N`, `D`) or positive integers:

- Every symbolic dimension used in an `out` tensor must appear in at least one `in` (or `inout`) tensor so the runtime can bind shapes automatically from input arrays (`KLE0111` if unbound).
- Reading from an `out` buffer or writing to an `in` buffer is a compile-time error (`KLE0105`).
- Buffer indexing `buf[i]` or `buf[r, c]` must match the declared rank (`KLE0104`) and lowers to row-major contiguous offsets automatically.
- Scalar parameters (`eps: scalar<f32>`) are passed by the runtime without triggering kernel recompilation when scalar values change.

## 4. Statements, Expressions, and Builtin Ops

Inside `parallel` or reduction blocks, use SSA `let` bindings, `if`/`else` guards, and indexed output assignments:

- **Arithmetic and comparisons:** `+`, `-`, `*`, `/`, `%` (integers only), unary `-`, `!`, and `==`, `!=`, `<`, `<=`, `>`, `>=` (returning `bool`).
- **Explicit casts:** `cast<f32>(x)`, `cast<T>(acc)`.
- **Unary float builtins:** `exp(x)`, `log(x)`, `sqrt(x)`, `rsqrt(x)`, `silu(x)`, `gelu(x)` (tanh approximation), `tanh(x)`.
- **Binary and ternary builtins:** `max(a, b)`, `min(a, b)`, `fma(a, b, c)`, `select(cond, when_true, when_false)`.

All operands of binary operators and multi-argument builtins must share an identical type (`KLE0106`). Every declared `out` buffer must be assigned at least once (`KLE0110`).

## 5. Parallel Loops and Reductions

Elementwise kernels iterate over 1D or multi-dimensional coordinate domains:

```text
parallel i in 0..N { ... }
parallel (r, c) in (0..M, 0..D) { ... }
```

Reduction kernels combine an outer `parallel` domain over output rows with a reduction expression along the inner axis:

```text
reduce_sum<f32>(c in 0..N) { <optional let stmts> <yield_expr> }
reduce_max<f32>(c in 0..N) { <optional let stmts> <yield_expr> }
reduce_min<f32>(c in 0..N) { <optional let stmts> <yield_expr> }
```

The code generator maps each outer coordinate to one Metal threadgroup (choosing `32`, `128`, or `256` threads depending on `N`), accumulates with four independent registers in a coalesced strided loop, reduces across lanes with `metal::simd_sum` / `simd_max` / `simd_min`, combines SIMDgroup partials through threadgroup memory when needed, and writes the final result from thread `0`. Identity values (`0.0f`, `-INFINITY`, `+INFINITY`) are inserted automatically so all-negative rows and length-`1` rows remain exact.

## 6. Worked Examples

### Elementwise Vector Addition (`vec_add`)

```text
kernel vec_add<T: float>(
    a: in tensor<T>[N],
    b: in tensor<T>[N],
    out: out tensor<T>[N],
) {
    parallel i in 0..N {
        out[i] = a[i] + b[i];
    }
}
```

### Fused Elementwise Activation (`fused_silu_mul`)

```text
kernel fused_silu_mul<T: float>(
    gate: in tensor<T>[M, D],
    up: in tensor<T>[M, D],
    out: out tensor<T>[M, D],
) {
    parallel (r, c) in (0..M, 0..D) {
        let g = cast<f32>(gate[r, c]);
        let u = cast<f32>(up[r, c]);
        out[r, c] = cast<T>(silu(g) * u);
    }
}
```

### Last-Axis FP32-Accumulated Reduction (`row_sum`)

```text
kernel row_sum<T: float>(
    x: in tensor<T>[M, N],
    out: out tensor<T>[M],
) {
    parallel r in 0..M {
        let total = reduce_sum<f32>(c in 0..N) {
            cast<f32>(x[r, c])
        };
        out[r] = cast<T>(total);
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

## 7. Diagnostics and Verification Checklist

Compiler failures emit JSON matching `lang/contract/v0.2.json#/cli_schema/compile_diagnostics` with error codes `KLE0001`–`KLE0111`, exact `file/line/col/end_line/end_col` spans, and actionable `fix_hints`:

```json
{
  "contract_version": "0.1",
  "ok": false,
  "target": "mlx_metal_kernel",
  "diagnostics": [
    {
      "severity": "error",
      "code": "KLE0109",
      "message": "Contract v0.2 forbids low-precision accumulator 'f16' in `reduce_sum`; reductions must accumulate in f32.",
      "span": { "file": "row_sum.x", "line": 6, "col": 32, "end_line": 6, "end_col": 34 },
      "fix_hints": [{ "summary": "Accumulate in f32 using `reduce_sum<f32>(...)`.", "replacement": "f32" }]
    }
  ]
}
```

- Check `KLE0106` (missing `cast<f32>` or `cast<T>`), `KLE0109` (non-`f32` sum accumulator), `KLE0104` (index rank mismatch), and `KLE0105` (access mode violation).
- Verify with `python -m lang run k.x --ref ref.py`, which checks `fp32` (`1e-5`), `fp16` (`0.01`), and `bf16` (`0.02`) tolerances across odd and sub-threadgroup shapes (`1`, `7`, `15`, `31`, `33`, ...) and benchmarks via ABBA Student-t 95% CIs.
- Benchmark runs record `memory_pressure -Q` and `sysctl vm.swapusage` before and after execution, flagging runs when swap usage grows by more than 64 MB, and use `ProcessInfo.thermalState` only because `powermetrics` GPU frequency gating is unavailable without passwordless sudo on this host.
