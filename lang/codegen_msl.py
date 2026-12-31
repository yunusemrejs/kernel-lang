"""Body-only MSL codegen targeting the frozen mlx_metal_kernel ABI (Contract v0.2)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from lang.ast import (
    AssignStmt,
    BarrierStmt,
    BinaryExpr,
    BoolLit,
    BufferParam,
    CallExpr,
    CastExpr,
    Expr,
    ForStmt,
    IdentExpr,
    IfStmt,
    IndexExpr,
    LetStmt,
    NumberLit,
    ParallelStmt,
    ReduceExpr,
    ScalarParam,
    SharedDecl,
    Stmt,
    TileOpStmt,
    UnaryExpr,
)
from lang.codegen_m3 import (
    TuneConfig,
    emit_barrier_stmt,
    emit_for_stmt,
    emit_shared_decl,
    emit_tg_cached_softmax_branch,
    emit_tile_op_stmt,
)
from lang.codegen_m4 import (
    DEFAULT_GEMM_TUNE_CONFIG,
    GemmTuneConfig,
    emit_explicit_simdgroup_kernel,
    emit_gemm_kernel,
    resolve_gemm_grid_and_tg,
)
from lang.codegen_m5 import (
    DEFAULT_QMM_TUNE_CONFIG,
    QmmTuneConfig,
    emit_qmm_kernel,
    resolve_qmm_grid_and_tg,
)
from lang.ir import KernelIR

# Metal type names matching MLX 0.33.0 custom metal_kernel headers
IR_TO_METAL_TYPE: dict[str, str] = {
    "f32": "float",
    "f16": "half",
    "bf16": "bfloat16_t",
    "i32": "int",
    "u32": "uint",
    "u16": "ushort",
    "u8": "uchar",
    "i8": "char",
    "bool": "bool",
}

IR_TO_MLX_DTYPE_NAME: dict[str, str] = {
    "f32": "mx.float32",
    "f16": "mx.float16",
    "bf16": "mx.bfloat16",
    "i32": "mx.int32",
    "u32": "mx.uint32",
    "u16": "mx.uint16",
    "u8": "mx.uint8",
    "i8": "mx.int8",
    "bool": "mx.bool_",
}

ALIAS_TO_IR_DTYPE: dict[str, str] = {
    "fp32": "f32",
    "f32": "f32",
    "float32": "f32",
    "fp16": "f16",
    "f16": "f16",
    "float16": "f16",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "i32": "i32",
    "int32": "i32",
    "u32": "u32",
    "uint32": "u32",
    "u16": "u16",
    "uint16": "u16",
    "u8": "u8",
    "uint8": "u8",
    "i8": "i8",
    "int8": "i8",
    "bool": "bool",
}

_REDUCE_CONFIG: dict[str, tuple[str, str, str]] = {
    "reduce_sum": ("0.0f", "{acc} += {val};", "metal::simd_sum"),
    "reduce_max": ("-INFINITY", "{acc} = metal::max({acc}, {val});", "metal::simd_max"),
    "reduce_min": ("INFINITY", "{acc} = metal::min({acc}, {val});", "metal::simd_min"),
}


@dataclass(frozen=True)
class MlxMetalKernelArtifact:
    """Frozen ABI mlx_metal_kernel artifact matching lang/contract/v0.2.json."""

    name: str
    input_names: list[str]
    output_names: list[str]
    source: str
    header: str
    template: list[list[str]]
    grid: list[int | str]
    threadgroup: list[int | str]
    output_shapes: list[list[int | str]]
    output_dtypes: list[str]
    kind: str
    ensure_row_contiguous: bool
    ir: KernelIR
    tune_config: TuneConfig = TuneConfig()
    gemm_config: GemmTuneConfig | None = None
    qmm_config: QmmTuneConfig | None = None

    def with_tune_config(self, cfg: TuneConfig) -> "MlxMetalKernelArtifact":
        """Re-lower this kernel's verified IR with a different TuneConfig."""
        return generate_mlx_metal_kernel(self.ir, tune_config=cfg, gemm_config=self.gemm_config, qmm_config=self.qmm_config)

    def with_gemm_config(self, cfg: GemmTuneConfig) -> "MlxMetalKernelArtifact":
        """Re-lower this GEMM kernel's verified IR with a different GemmTuneConfig."""
        return generate_mlx_metal_kernel(self.ir, tune_config=self.tune_config, gemm_config=cfg, qmm_config=self.qmm_config)

    def with_qmm_config(self, cfg: QmmTuneConfig) -> "MlxMetalKernelArtifact":
        """Re-lower this QMM kernel's verified IR with a different QmmTuneConfig."""
        return generate_mlx_metal_kernel(self.ir, tune_config=self.tune_config, gemm_config=self.gemm_config, qmm_config=cfg)

    def to_abi_dict(self) -> dict[str, Any]:
        """Export dict with all required_fields of codegen_abi.targets.mlx_metal_kernel."""
        return {
            "name": self.name,
            "input_names": list(self.input_names),
            "output_names": list(self.output_names),
            "source": self.source,
            "header": self.header,
            "template": [list(t) for t in self.template],
            "grid": list(self.grid),
            "threadgroup": list(self.threadgroup),
            "output_shapes": [list(s) for s in self.output_shapes],
            "output_dtypes": list(self.output_dtypes),
            "ensure_row_contiguous": self.ensure_row_contiguous,
        }

    def build_mlx_kernel(self) -> Any:
        """Instantiate an mlx.core.fast.metal_kernel callable."""
        import mlx.core as mx

        return mx.fast.metal_kernel(
            name=self.name,
            input_names=self.input_names,
            output_names=self.output_names,
            source=self.source,
            header=self.header,
            ensure_row_contiguous=self.ensure_row_contiguous,
        )

    def resolve_launch(
        self,
        input_arrays: Sequence[Any],
        *,
        scalars: dict[str, int | float | bool] | None = None,
    ) -> dict[str, Any]:
        """Compute concrete template, grid, threadgroup, output_shapes, output_dtypes for inputs."""
        import mlx.core as mx

        scalar_map = dict(scalars or {})
        in_bufs = [b for b in self.ir.buffers if b["access"] in ("read", "read_write")]
        out_bufs = [b for b in self.ir.buffers if b["access"] == "write"]

        if len(input_arrays) != len(in_bufs):
            raise ValueError(
                f"Kernel '{self.name}' expects {len(in_bufs)} input tensor(s), got {len(input_arrays)}"
            )

        # Bind symbolic dimensions, rank-polymorphic leading shape, and generic type parameters
        dims: dict[str, int] = {}
        type_bindings: dict[str, Any] = {}
        poly_prefix: tuple[int, ...] | None = None
        buf_extents: dict[str, tuple[int, int]] = {}
        for buf_meta, arr in zip(in_bufs, input_arrays):
            shape = tuple(int(d) for d in arr.shape)
            numel = math.prod(shape) if shape else 0
            if buf_meta.get("rank_polymorphic"):
                k = int(buf_meta.get("trailing_rank", 0))
                min_r = int(buf_meta.get("min_rank", 1))
                max_r = int(buf_meta.get("max_rank", 4))
                if not (min_r <= len(shape) <= max_r):
                    raise ValueError(
                        f"Input '{buf_meta['name']}' expects rank in {min_r}..{max_r}, got shape {shape}"
                    )
                prefix = shape[:-k] if k > 0 else shape
                trailing_actual = shape[-k:] if k > 0 else ()
                if poly_prefix is None:
                    poly_prefix = prefix
                elif poly_prefix != prefix:
                    raise ValueError(
                        f"Rank-polymorphic leading shape mismatch on '{buf_meta['name']}': "
                        f"expected {poly_prefix}, got {prefix}"
                    )
                for expected_dim, actual_dim in zip(buf_meta["shape"][1:], trailing_actual):
                    if isinstance(expected_dim, int):
                        if expected_dim != actual_dim:
                            raise ValueError(
                                f"Input '{buf_meta['name']}' static dim mismatch: expected {expected_dim}, got {actual_dim}"
                            )
                    else:
                        if expected_dim in dims and dims[expected_dim] != actual_dim:
                            raise ValueError(
                                f"Dimension '{expected_dim}' mismatch: {dims[expected_dim]} vs {actual_dim}"
                            )
                        dims[expected_dim] = actual_dim
                batch_size = math.prod(prefix) if prefix else 1
                buf_extents[buf_meta["name"]] = (numel, batch_size)
            else:
                if len(shape) != buf_meta["rank"]:
                    raise ValueError(
                        f"Input '{buf_meta['name']}' expects rank {buf_meta['rank']}, got shape {shape}"
                    )
                for expected_dim, actual_dim in zip(buf_meta["shape"], shape):
                    if isinstance(expected_dim, int):
                        if expected_dim != actual_dim:
                            raise ValueError(
                                f"Input '{buf_meta['name']}' static dim mismatch: expected {expected_dim}, got {actual_dim}"
                            )
                    else:
                        if expected_dim in dims and dims[expected_dim] != actual_dim:
                            raise ValueError(
                                f"Dimension '{expected_dim}' mismatch: {dims[expected_dim]} vs {actual_dim}"
                            )
                        dims[expected_dim] = actual_dim
                buf_extents[buf_meta["name"]] = (numel, shape[0] if shape else 1)
            gdt = buf_meta["generic_dtype"]
            if gdt in self.ir.type_params:
                if gdt in type_bindings and type_bindings[gdt] != arr.dtype:
                    raise ValueError(
                        f"Type parameter '{gdt}' dtype mismatch: {type_bindings[gdt]} vs {arr.dtype}"
                    )
                type_bindings[gdt] = arr.dtype

        def _resolve_mx_dtype(gdt: str) -> Any:
            if gdt in type_bindings:
                return type_bindings[gdt]
            mapping = {
                "f32": mx.float32,
                "f16": mx.float16,
                "bf16": mx.bfloat16,
                "i32": mx.int32,
                "u32": mx.uint32,
                "u16": mx.uint16,
                "u8": mx.uint8,
                "i8": mx.int8,
                "bool": mx.bool_,
            }
            return mapping[gdt]

        # Build concrete input list (tensor buffers followed by 1-element scalar buffers)
        call_inputs: list[Any] = list(input_arrays)
        for sc in self.ir.scalars:
            if sc["name"] not in scalar_map:
                raise ValueError(f"Missing required scalar argument '{sc['name']}' for kernel '{self.name}'")
            sc_dtype = _resolve_mx_dtype(sc["generic_dtype"])
            call_inputs.append(mx.array([scalar_map[sc["name"]]], dtype=sc_dtype))

        out_shapes: list[tuple[int, ...]] = []
        out_dtypes: list[Any] = []
        for ob in out_bufs:
            if ob.get("rank_polymorphic"):
                if poly_prefix is None:
                    raise ValueError(f"Output '{ob['name']}' has unbound rank-polymorphic leading shape")
                trailing_resolved = tuple(
                    int(d) if isinstance(d, int) else int(dims[d]) for d in ob["shape"][1:]
                )
                resolved_shape = poly_prefix + trailing_resolved
                if not resolved_shape:
                    raise ValueError(
                        f"Output '{ob['name']}' resolved to an empty 0D shape from rank-polymorphic input"
                    )
            else:
                resolved_shape = tuple(
                    int(d) if isinstance(d, int) else int(dims[d]) for d in ob["shape"]
                )
            out_shapes.append(resolved_shape)
            out_dtypes.append(_resolve_mx_dtype(ob["generic_dtype"]))

        template_args: list[tuple[str, Any]] = [
            (tp_name, type_bindings.get(tp_name, mx.float32)) for tp_name in self.ir.type_params
        ]

        # Compute concrete (grid, threadgroup)
        p_stmt = next(s for s in self.ir.ast.body if isinstance(s, ParallelStmt))
        if self.kind == "qmm":
            m_dim = _eval_dim_expr(p_stmt.ranges[0].end, dims, buf_extents)
            n_dim = _eval_dim_expr(p_stmt.ranges[1].end, dims, buf_extents)
            rt_dtype = "bf16"
            if input_arrays:
                dt0 = input_arrays[0].dtype
                if dt0 == mx.float32:
                    rt_dtype = "fp32"
                elif dt0 == mx.float16:
                    rt_dtype = "fp16"
                elif dt0 == mx.bfloat16:
                    rt_dtype = "bf16"
            qcfg = self.qmm_config or DEFAULT_QMM_TUNE_CONFIG
            grid, threadgroup = resolve_qmm_grid_and_tg(m_dim, n_dim, qcfg, rt_dtype)
        elif self.kind == "gemm":
            m_dim = _eval_dim_expr(p_stmt.ranges[0].end, dims, buf_extents)
            n_dim = _eval_dim_expr(p_stmt.ranges[1].end, dims, buf_extents)
            rt_dtype = "fp32"
            if input_arrays:
                dt0 = input_arrays[0].dtype
                if dt0 == mx.float16:
                    rt_dtype = "fp16"
                elif dt0 == mx.bfloat16:
                    rt_dtype = "bf16"
            gcfg = self.gemm_config or DEFAULT_GEMM_TUNE_CONFIG
            grid, threadgroup = resolve_gemm_grid_and_tg(m_dim, n_dim, gcfg, rt_dtype)
        elif self.kind == "simdgroup":
            if len(p_stmt.ranges) >= 2:
                m_dim = _eval_dim_expr(p_stmt.ranges[0].end, dims, buf_extents)
                n_dim = _eval_dim_expr(p_stmt.ranges[1].end, dims, buf_extents)
                tm = p_stmt.tile_sizes[0] or 8
                tn = p_stmt.tile_sizes[1] or 8
                grid = (max(1, (n_dim + tn - 1) // tn) * 32, max(1, (m_dim + tm - 1) // tm), 1)
            else:
                m_dim = _eval_dim_expr(p_stmt.ranges[0].end, dims, buf_extents)
                tm = p_stmt.tile_sizes[0] or 8
                grid = (max(1, (m_dim + tm - 1) // tm) * 32, 1, 1)
            threadgroup = (32, 1, 1)
        elif self.kind == "elementwise":
            total_elems = 1
            for rng in p_stmt.ranges:
                total_elems *= _eval_dim_expr(rng.end, dims, buf_extents)
            grid_x = max(1, (total_elems + 3) // 4)
            tg_x = min(256, grid_x)
            grid = (grid_x, 1, 1)
            threadgroup = (tg_x, 1, 1)
        else:
            outer_total = 1
            for rng in p_stmt.ranges:
                outer_total *= _eval_dim_expr(rng.end, dims, buf_extents)
            red_expr = _find_first_reduce(p_stmt.body)
            if red_expr is not None:
                try:
                    inner_n = _eval_dim_expr(red_expr.iter_range.end, dims, buf_extents)
                except (KeyError, ValueError):
                    # Loop-dependent inner bound (e.g. causal `0..(i + 1)`): size TG from last input dim
                    inner_n = int(input_arrays[0].shape[-1]) if input_arrays and input_arrays[0].shape else 256
            else:
                inner_n = _infer_coop_inner_dim(p_stmt.body, dims, buf_extents)
            if self.tune_config.tg_size is not None:
                tg_x = int(self.tune_config.tg_size)
            elif inner_n <= 128:
                tg_x = 32
            elif inner_n <= 512:
                tg_x = 128
            else:
                tg_x = 256
            grid = (max(1, outer_total) * tg_x, 1, 1)
            threadgroup = (tg_x, 1, 1)

        return {
            "inputs": call_inputs,
            "template": template_args,
            "grid": grid,
            "threadgroup": threadgroup,
            "output_shapes": out_shapes,
            "output_dtypes": out_dtypes,
        }


def _eval_dim_expr(
    expr: Expr,
    dims: dict[str, int],
    buf_extents: dict[str, tuple[int, int]] | None = None,
) -> int:
    if isinstance(expr, IdentExpr):
        return int(dims[expr.name])
    if isinstance(expr, NumberLit) and not expr.is_float:
        return int(expr.value)
    if isinstance(expr, CallExpr) and len(expr.args) == 1 and isinstance(expr.args[0], IdentExpr):
        ext = (buf_extents or {}).get(expr.args[0].name)
        if ext is not None:
            if expr.callee == "numel":
                return int(ext[0])
            if expr.callee == "batch":
                return int(ext[1])
    if isinstance(expr, BinaryExpr):
        l = _eval_dim_expr(expr.left, dims, buf_extents)
        r = _eval_dim_expr(expr.right, dims, buf_extents)
        if expr.op == "+":
            return l + r
        if expr.op == "-":
            return l - r
        if expr.op == "*":
            return l * r
        if expr.op == "/":
            return l // r
    raise ValueError(f"Unsupported dimension expression in launch bounds: {expr!r}")


def _find_first_reduce(stmts: Sequence[Stmt]) -> ReduceExpr | None:
    for st in stmts:
        if isinstance(st, LetStmt):
            found = _find_reduce_in_expr(st.value)
            if found is not None:
                return found
        elif isinstance(st, AssignStmt):
            found = _find_reduce_in_expr(st.value)
            if found is not None:
                return found
        elif isinstance(st, IfStmt):
            found = _find_first_reduce(st.then_body) or _find_first_reduce(st.else_body)
            if found is not None:
                return found
        elif isinstance(st, ForStmt):
            found = _find_first_reduce(st.body)
            if found is not None:
                return found
    return None


def _infer_coop_inner_dim(
    stmts: Sequence[Stmt],
    dims: dict[str, int],
    buf_extents: dict[str, tuple[int, int]] | None = None,
) -> int:
    for st in stmts:
        if isinstance(st, ForStmt):
            if st.tile_size is not None:
                return int(st.tile_size)
            try:
                return _eval_dim_expr(st.iter_range.end, dims, buf_extents)
            except (KeyError, ValueError):
                return 256
        if isinstance(st, SharedDecl):
            return int(st.size)
        if isinstance(st, IfStmt):
            found = _infer_coop_inner_dim(st.then_body, dims, buf_extents)
            if found != 256:
                return found
    return 256


def _find_reduce_in_expr(expr: Expr) -> ReduceExpr | None:
    if isinstance(expr, ReduceExpr):
        return expr
    if isinstance(expr, UnaryExpr):
        return _find_reduce_in_expr(expr.operand)
    if isinstance(expr, BinaryExpr):
        return _find_reduce_in_expr(expr.left) or _find_reduce_in_expr(expr.right)
    if isinstance(expr, CastExpr):
        return _find_reduce_in_expr(expr.expr)
    if isinstance(expr, CallExpr):
        for a in expr.args:
            found = _find_reduce_in_expr(a)
            if found is not None:
                return found
    return None


class _MslEmitter:
    def __init__(self, ir: KernelIR, tune_config: TuneConfig | None = None) -> None:
        self.ir = ir
        self.tune = tune_config or TuneConfig()
        self.tune.validate()
        self.buffers: dict[str, dict[str, Any]] = {b["name"]: b for b in ir.buffers}
        self.shared_types: dict[str, str] = {}
        self.scalars: dict[str, dict[str, Any]] = {s["name"]: s for s in ir.scalars}
        self.reduce_counter = 0
        self.for_counter = 0

    def _metal_type(self, type_name: str) -> str:
        if type_name in self.ir.type_params:
            return type_name
        return IR_TO_METAL_TYPE[type_name]

    def _linear_index(self, buf_name: str, indices: Sequence[Expr], env_renames: dict[str, str]) -> str:
        if buf_name not in self.buffers:
            # 1D threadgroup shared buffer
            return self._emit_expr(indices[0], env_renames)
        buf = self.buffers[buf_name]
        shape = buf["shape"]
        if len(indices) == 1:
            return self._emit_expr(indices[0], env_renames)
        # Row-major linearization: ((i0 * D1 + i1) * D2 + i2)...
        acc = f"uint({self._emit_expr(indices[0], env_renames)})"
        for axis in range(1, len(indices)):
            dim_s = str(shape[axis])
            idx_s = f"uint({self._emit_expr(indices[axis], env_renames)})"
            acc = f"(({acc}) * {dim_s} + {idx_s})"
        return acc

    def _emit_expr(self, expr: Expr, env_renames: dict[str, str]) -> str:
        if isinstance(expr, NumberLit):
            if expr.is_float:
                raw = expr.raw
                if not raw.endswith("f"):
                    raw = f"{raw}f"
                return raw
            return f"{int(expr.value)}"

        if isinstance(expr, BoolLit):
            return "true" if expr.value else "false"

        if isinstance(expr, IdentExpr):
            return env_renames.get(expr.name, expr.name)

        if isinstance(expr, IndexExpr):
            lin = self._linear_index(expr.target, expr.indices, env_renames)
            return f"{expr.target}[{lin}]"

        if isinstance(expr, UnaryExpr):
            return f"({expr.op}{self._emit_expr(expr.operand, env_renames)})"

        if isinstance(expr, BinaryExpr):
            l = self._emit_expr(expr.left, env_renames)
            r = self._emit_expr(expr.right, env_renames)
            return f"({l} {expr.op} {r})"

        if isinstance(expr, CastExpr):
            mt = self._metal_type(expr.target_type.name)
            return f"static_cast<{mt}>({self._emit_expr(expr.expr, env_renames)})"

        if isinstance(expr, CallExpr):
            if expr.callee == "numel" and len(expr.args) == 1 and isinstance(expr.args[0], IdentExpr):
                return f"_numel_{expr.args[0].name}"
            if expr.callee == "batch" and len(expr.args) == 1 and isinstance(expr.args[0], IdentExpr):
                return f"_batch_{expr.args[0].name}"
            args = [self._emit_expr(a, env_renames) for a in expr.args]
            fn = expr.callee
            if fn == "silu":
                x = args[0]
                return f"(({x}) / (1.0f + metal::exp(-({x}))))"
            if fn == "gelu":
                x = args[0]
                return f"(0.5f * ({x}) * (1.0f + metal::tanh(0.7978845608f * (({x}) + 0.044715f * ({x}) * ({x}) * ({x})))))"
            if fn == "select":
                # Contract v0.2: metal::select(b, a, cond) returns a when cond is true
                return f"metal::select({args[2]}, {args[1]}, {args[0]})"
            if fn == "unpack_u4":
                return f"((uint({args[0]}) >> (uint({args[1]}) * 4u)) & 0xFu)"
            if fn == "unpack_bits":
                bits = int(expr.args[2].value) if isinstance(expr.args[2], NumberLit) else 4
                mask = (1 << bits) - 1
                return f"((uint({args[0]}) >> (uint({args[1]}) * {bits}u)) & {mask}u)"
            if fn == "dequant_affine":
                return f"metal::fma(static_cast<float>({args[0]}), static_cast<float>({args[1]}), static_cast<float>({args[2]}))"
            if fn == "popcount":
                return f"metal::popcount({args[0]})"
            return f"metal::{fn}({', '.join(args)})"

        raise ValueError(f"Unsupported expression in inline emitter: {expr!r}")

    def _emit_dim_and_scalar_prolog(self) -> list[str]:
        lines: list[str] = []
        for dim_name, (buf_name, axis) in self.ir.dim_bindings.items():
            if axis >= 0:
                lines.append(f"const uint {dim_name} = uint({buf_name}_shape[{axis}]);")
            else:
                lines.append(f"const uint {dim_name} = uint({buf_name}_shape[{buf_name}_ndim - {-axis}]);")
        for buf_name in self.ir.queried_numels:
            lines.append(f"uint _numel_{buf_name} = 1u;")
            lines.append(f"for (int _d = 0; _d < {buf_name}_ndim; ++_d) {{ _numel_{buf_name} *= uint({buf_name}_shape[_d]); }}")
        for buf_name in self.ir.queried_batches:
            k = int(self.buffers[buf_name].get("trailing_rank", 0))
            lines.append(f"uint _batch_{buf_name} = 1u;")
            end_expr = f"{buf_name}_ndim" if k == 0 else f"({buf_name}_ndim - {k})"
            lines.append(f"for (int _d = 0; _d < {end_expr}; ++_d) {{ _batch_{buf_name} *= uint({buf_name}_shape[_d]); }}")
        for sc in self.ir.scalars:
            mt = self._metal_type(sc["generic_dtype"])
            lines.append(f"const {mt} {sc['name']} = {sc['name']}__buf[0];")
        return lines

    def _emit_elementwise_stmt(
        self,
        stmt: Stmt,
        lines: list[str],
        indent: str,
        env_renames: dict[str, str],
    ) -> None:
        if isinstance(stmt, LetStmt):
            rhs = self._emit_expr(stmt.value, env_renames)
            if stmt.dtype is not None:
                mt = self._metal_type(stmt.dtype.name)
                lines.append(f"{indent}const {mt} {stmt.name} = {rhs};")
            else:
                lines.append(f"{indent}const auto {stmt.name} = {rhs};")
        elif isinstance(stmt, AssignStmt):
            lin = self._linear_index(stmt.target, stmt.indices, env_renames)
            rhs = self._emit_expr(stmt.value, env_renames)
            lines.append(f"{indent}{stmt.target}[{lin}] = {rhs};")
        elif isinstance(stmt, IfStmt):
            cond = self._emit_expr(stmt.cond, env_renames)
            lines.append(f"{indent}if ({cond}) {{")
            for s in stmt.then_body:
                self._emit_elementwise_stmt(s, lines, indent + "    ", env_renames)
            if stmt.else_body:
                lines.append(f"{indent}}} else {{")
                for s in stmt.else_body:
                    self._emit_elementwise_stmt(s, lines, indent + "    ", env_renames)
            lines.append(f"{indent}}}")

    def emit_elementwise(self, p_stmt: ParallelStmt) -> str:
        lines = self._emit_dim_and_scalar_prolog()
        bounds = [self._emit_expr(r.end, {}) for r in p_stmt.ranges]
        if len(bounds) == 1:
            lines.append(f"const uint _total = uint({bounds[0]});")
        else:
            prod = " * ".join(f"uint({b})" for b in bounds)
            lines.append(f"const uint _total = {prod};")
        lines.append("const uint _base = thread_position_in_grid.x * 4u;")

        def _emit_coord_unpack(target_lines: list[str], ind: str) -> None:
            if len(p_stmt.vars) == 1:
                target_lines.append(f"{ind}const uint {p_stmt.vars[0]} = _flat;")
            else:
                target_lines.append(f"{ind}uint _rem = _flat;")
                # Extract from innermost to outermost
                for vname, bnd in reversed(list(zip(p_stmt.vars, bounds))):
                    if vname == p_stmt.vars[0]:
                        target_lines.append(f"{ind}const uint {vname} = _rem;")
                    else:
                        target_lines.append(f"{ind}const uint {vname} = _rem % uint({bnd});")
                        target_lines.append(f"{ind}_rem /= uint({bnd});")

        # Fast unrolled 4-wide path (no inner bounds check)
        lines.append("if (_base + 3u < _total) {")
        lines.append("    #pragma unroll")
        lines.append("    for (uint _u = 0u; _u < 4u; ++_u) {")
        lines.append("        const uint _flat = _base + _u;")
        _emit_coord_unpack(lines, "        ")
        for st in p_stmt.body:
            self._emit_elementwise_stmt(st, lines, "        ", {})
        lines.append("    }")
        lines.append("} else {")
        lines.append("    for (uint _u = 0u; _u < 4u; ++_u) {")
        lines.append("        const uint _flat = _base + _u;")
        lines.append("        if (_flat < _total) {")
        _emit_coord_unpack(lines, "            ")
        for st in p_stmt.body:
            self._emit_elementwise_stmt(st, lines, "            ", {})
        lines.append("        }")
        lines.append("    }")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def _emit_reduce_expr_to_var(self, red: ReduceExpr, lines: list[str], indent: str) -> str:
        idx = self.reduce_counter
        self.reduce_counter += 1
        acc_var = f"_red_{idx}"
        acc_type = self._metal_type(red.acc_dtype.name) if red.acc_dtype is not None else "float"
        ident_val, combine_tmpl, simd_fn = _REDUCE_CONFIG[red.op]
        if acc_type in ("int", "uint"):
            if red.op == "reduce_sum":
                ident_val = "0"
            elif red.op == "reduce_max":
                ident_val = "INT_MIN" if acc_type == "int" else "0u"
            elif red.op == "reduce_min":
                ident_val = "INT_MAX" if acc_type == "int" else "UINT_MAX"

        bound_expr = self._emit_expr(red.iter_range.end, {})
        u = max(1, int(self.tune.unroll))
        lines.append(f"{indent}{acc_type} {acc_var} = {ident_val};")
        lines.append(f"{indent}{{")
        lines.append(f"{indent}    const uint _red_n = uint({bound_expr});")
        lines.append(f"{indent}    uint _c = _tid;")
        if u > 1:
            acc_decls = ", ".join(f"_a{k} = {ident_val}" for k in range(u))
            lines.append(f"{indent}    {acc_type} {acc_decls};")
            lines.append(f"{indent}    const uint _stride_u = _tpg * {u}u;")
            lines.append(f"{indent}    for (; _c + _tpg * {u - 1}u < _red_n; _c += _stride_u) {{")
            for lane_k in range(u):
                offset_expr = "_c" if lane_k == 0 else f"(_c + _tpg * {lane_k}u)"
                lines.append(f"{indent}        {{")
                lines.append(f"{indent}            const uint {red.iter_var} = {offset_expr};")
                for st in red.body_stmts:
                    self._emit_elementwise_stmt(st, lines, indent + "            ", {})
                val_code = self._emit_expr(red.yield_expr, {})
                lines.append(f"{indent}            const {acc_type} _v = {val_code};")
                lines.append(f"{indent}            {combine_tmpl.format(acc=f'_a{lane_k}', val='_v')}")
                lines.append(f"{indent}        }}")
            lines.append(f"{indent}    }}")
            if red.op == "reduce_sum":
                lines.append(f"{indent}    {acc_var} = " + " + ".join(f"_a{k}" for k in range(u)) + ";")
            elif red.op == "reduce_max":
                expr_m = "_a0"
                for k in range(1, u):
                    expr_m = f"metal::max({expr_m}, _a{k})"
                lines.append(f"{indent}    {acc_var} = {expr_m};")
            else:
                expr_m = "_a0"
                for k in range(1, u):
                    expr_m = f"metal::min({expr_m}, _a{k})"
                lines.append(f"{indent}    {acc_var} = {expr_m};")
        lines.append(f"{indent}    for (; _c < _red_n; _c += _tpg) {{")
        lines.append(f"{indent}        const uint {red.iter_var} = _c;")
        for st in red.body_stmts:
            self._emit_elementwise_stmt(st, lines, indent + "        ", {})
        val_code = self._emit_expr(red.yield_expr, {})
        lines.append(f"{indent}        const {acc_type} _v = {val_code};")
        lines.append(f"{indent}        {combine_tmpl.format(acc=acc_var, val='_v')}")
        lines.append(f"{indent}    }}")
        lines.append(f"{indent}}}")
        lines.append(f"{indent}{acc_var} = {simd_fn}({acc_var});")
        lines.append(f"{indent}if (_num_simds > 1u) {{")
        lines.append(f"{indent}    if (_simd_lane == 0u) {{")
        lines.append(f"{indent}        _tg_scratch[_simd_id] = static_cast<float>({acc_var});")
        lines.append(f"{indent}    }}")
        lines.append(f"{indent}    threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
        lines.append(f"{indent}    if (_simd_id == 0u) {{")
        lines.append(
            f"{indent}        {acc_type} _sval = (_simd_lane < _num_simds) ? static_cast<{acc_type}>(_tg_scratch[_simd_lane]) : {ident_val};"
        )
        lines.append(f"{indent}        _sval = {simd_fn}(_sval);")
        lines.append(f"{indent}        if (_simd_lane == 0u) {{")
        lines.append(f"{indent}            _tg_broadcast = static_cast<float>(_sval);")
        lines.append(f"{indent}        }}")
        lines.append(f"{indent}    }}")
        lines.append(f"{indent}    threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
        lines.append(f"{indent}    {acc_var} = static_cast<{acc_type}>(_tg_broadcast);")
        lines.append(f"{indent}}}")
        return acc_var

    def _hoist_reduces(self, expr: Expr, lines: list[str], indent: str) -> Expr:
        if isinstance(expr, ReduceExpr):
            var_name = self._emit_reduce_expr_to_var(expr, lines, indent)
            return IdentExpr(var_name, expr.span)
        if isinstance(expr, UnaryExpr):
            return UnaryExpr(expr.op, self._hoist_reduces(expr.operand, lines, indent), expr.span)
        if isinstance(expr, BinaryExpr):
            return BinaryExpr(
                expr.op,
                self._hoist_reduces(expr.left, lines, indent),
                self._hoist_reduces(expr.right, lines, indent),
                expr.span,
            )
        if isinstance(expr, CastExpr):
            return CastExpr(expr.target_type, self._hoist_reduces(expr.expr, lines, indent), expr.span)
        if isinstance(expr, CallExpr):
            new_args = tuple(self._hoist_reduces(a, lines, indent) for a in expr.args)
            return CallExpr(expr.callee, new_args, expr.span)
        return expr

    def _emit_coop_stmt(self, st: Stmt, lines: list[str], indent: str, env_renames: dict[str, str]) -> None:
        if isinstance(st, SharedDecl):
            emit_shared_decl(self, st, lines, indent)
        elif isinstance(st, BarrierStmt):
            emit_barrier_stmt(st, lines, indent)
        elif isinstance(st, TileOpStmt):
            emit_tile_op_stmt(self, st, lines, indent, env_renames)
        elif isinstance(st, ForStmt):
            emit_for_stmt(self, st, lines, indent, env_renames, self.tune.unroll)
        elif isinstance(st, LetStmt):
            rewritten = self._hoist_reduces(st.value, lines, indent)
            self._emit_elementwise_stmt(
                LetStmt(st.name, st.name_span, st.dtype, rewritten, st.span),
                lines,
                indent,
                env_renames,
            )
        elif isinstance(st, AssignStmt):
            rewritten = self._hoist_reduces(st.value, lines, indent)
            lin = self._linear_index(st.target, st.indices, env_renames)
            rhs = self._emit_expr(rewritten, env_renames)
            lines.append(f"{indent}{st.target}[{lin}] = {rhs};")
        elif isinstance(st, IfStmt):
            cond = self._emit_expr(st.cond, env_renames)
            lines.append(f"{indent}if ({cond}) {{")
            for s in st.then_body:
                self._emit_coop_stmt(s, lines, indent + "    ", env_renames)
            if st.else_body:
                lines.append(f"{indent}}} else {{")
                for s in st.else_body:
                    self._emit_coop_stmt(s, lines, indent + "    ", env_renames)
            lines.append(f"{indent}}}")

    def emit_reduction(self, p_stmt: ParallelStmt) -> str:
        lines = self._emit_dim_and_scalar_prolog()
        bounds = [self._emit_expr(r.end, {}) for r in p_stmt.ranges]
        if len(bounds) == 1:
            lines.append(f"const uint _outer_total = uint({bounds[0]});")
        else:
            lines.append(f"const uint _outer_total = {' * '.join(f'uint({b})' for b in bounds)};")
        lines.append("const uint _tg_idx = threadgroup_position_in_grid.x;")
        lines.append("if (_tg_idx >= _outer_total) { return; }")
        lines.append("const uint _tid = thread_position_in_threadgroup.x;")
        lines.append("const uint _tpg = threads_per_threadgroup.x;")
        lines.append("const uint _simd_lane = thread_index_in_simdgroup;")
        lines.append("const uint _simd_id = simdgroup_index_in_threadgroup;")
        lines.append("const uint _num_simds = (_tpg + 31u) / 32u;")
        lines.append("threadgroup float _tg_scratch[32];")
        lines.append("threadgroup float _tg_broadcast;")

        if len(p_stmt.vars) == 1:
            lines.append(f"const uint {p_stmt.vars[0]} = _tg_idx;")
        else:
            lines.append("uint _rem = _tg_idx;")
            for vname, bnd in reversed(list(zip(p_stmt.vars, bounds))):
                if vname == p_stmt.vars[0]:
                    lines.append(f"const uint {vname} = _rem;")
                else:
                    lines.append(f"const uint {vname} = _rem % uint({bnd});")
                    lines.append(f"_rem /= uint({bnd});")

        if self.tune.tg_cache_elems > 0:
            fast_lines = emit_tg_cached_softmax_branch(self, p_stmt, self.tune.tg_cache_elems, self.tune.unroll)
            if fast_lines is not None:
                lines.extend(fast_lines)

        for st in p_stmt.body:
            if isinstance(st, AssignStmt) and st.target in self.buffers:
                rewritten = self._hoist_reduces(st.value, lines, "")
                lin = self._linear_index(st.target, st.indices, {})
                rhs = self._emit_expr(rewritten, {})
                lines.append("if (_tid == 0u) {")
                lines.append(f"    {st.target}[{lin}] = {rhs};")
                lines.append("}")
            else:
                self._emit_coop_stmt(st, lines, "", {})

        return "\n".join(lines) + "\n"


def generate_mlx_metal_kernel(
    ir: KernelIR,
    tune_config: TuneConfig | None = None,
    gemm_config: GemmTuneConfig | None = None,
    qmm_config: QmmTuneConfig | None = None,
) -> MlxMetalKernelArtifact:
    """Lower verified KernelIR into frozen ABI mlx_metal_kernel artifact."""
    cfg = tune_config or TuneConfig()
    cfg.validate()
    p_stmt = next(s for s in ir.ast.body if isinstance(s, ParallelStmt))
    emitter = _MslEmitter(ir, tune_config=cfg)

    header = ""
    resolved_gemm_cfg: GemmTuneConfig | None = None
    resolved_qmm_cfg: QmmTuneConfig | None = None
    if ir.kind == "qmm":
        if qmm_config is not None:
            resolved_qmm_cfg = qmm_config
        else:
            gm = ir.gemm_meta or {}
            bm = int(gm.get("bm", DEFAULT_QMM_TUNE_CONFIG.bm))
            bn = int(gm.get("bn", DEFAULT_QMM_TUNE_CONFIG.bn))
            bk = int(gm.get("bk", DEFAULT_QMM_TUNE_CONFIG.bk))
            wm = 2 if bm >= 16 else 1
            wn = 2 if bn >= 16 else 1
            vw = 2 if (bk // 8) % 2 == 0 else 1
            resolved_qmm_cfg = QmmTuneConfig(
                bm=bm,
                bn=bn,
                bk=bk,
                wm=wm,
                wn=wn,
                pad_a=8,
                pad_b=8,
                swizzle=4 if (bm >= 64 or bn >= 64) else 1,
                vec_w=vw,
                prefetch=True,
                tg_dtype="half",
            )
        header, source = emit_qmm_kernel(emitter, p_stmt, resolved_qmm_cfg)
    elif ir.kind == "gemm":
        if gemm_config is not None:
            resolved_gemm_cfg = gemm_config
        else:
            gm = ir.gemm_meta or {}
            bm = int(gm.get("bm", DEFAULT_GEMM_TUNE_CONFIG.bm))
            bn = int(gm.get("bn", DEFAULT_GEMM_TUNE_CONFIG.bn))
            bk = int(gm.get("bk", DEFAULT_GEMM_TUNE_CONFIG.bk))
            dbl = bool(gm.get("double_buffered", False))
            wm = 2 if bm >= 16 else 1
            wn = 2 if bn >= 16 else 1
            resolved_gemm_cfg = GemmTuneConfig(
                bm=bm,
                bn=bn,
                bk=bk,
                wm=wm,
                wn=wn,
                double_buffer=dbl,
                swizzle=4 if (bm >= 64 or bn >= 64) else 1,
                bf16_tg_fp32=True,
                split_m1=True,
            )
        header, source = emit_gemm_kernel(emitter, p_stmt, resolved_gemm_cfg)
    elif ir.kind == "simdgroup":
        header, source = emit_explicit_simdgroup_kernel(emitter, p_stmt)
    elif ir.kind == "reduction":
        source = emitter.emit_reduction(p_stmt)
    else:
        source = emitter.emit_elementwise(p_stmt)

    in_bufs = [b["name"] for b in ir.buffers if b["access"] in ("read", "read_write")]
    scalar_bufs = [f"{s['name']}__buf" for s in ir.scalars]
    input_names = in_bufs + scalar_bufs
    output_names = [b["name"] for b in ir.buffers if b["access"] == "write"]

    template_spec: list[list[str]] = [
        [tp_name, IR_TO_MLX_DTYPE_NAME.get("f32", "mx.float32")] for tp_name in ir.type_params
    ]
    out_shapes = [list(b["shape"]) for b in ir.buffers if b["access"] == "write"]
    out_dtypes = [
        IR_TO_MLX_DTYPE_NAME[b["dtype"]] for b in ir.buffers if b["access"] == "write"
    ]

    return MlxMetalKernelArtifact(
        name=ir.name,
        input_names=input_names,
        output_names=output_names,
        source=source,
        header=header,
        template=template_spec,
        grid=list(ir.grid["dims"]),
        threadgroup=list(ir.threadgroup["dims"]),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
        kind=ir.kind,
        ensure_row_contiguous=True,
        ir=ir,
        tune_config=cfg,
        gemm_config=resolved_gemm_cfg,
        qmm_config=resolved_qmm_cfg,
    )
