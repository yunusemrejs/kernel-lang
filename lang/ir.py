"""Semantic validation and Contract v0.2 Kernel IR lowering."""

from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import json
from pathlib import Path
from typing import Any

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
    KernelDecl,
    LetStmt,
    NumberLit,
    ParallelStmt,
    ReduceExpr,
    ScalarParam,
    SharedDecl,
    SimdgroupLoadExpr,
    SimdgroupOpStmt,
    SimdgroupZerosExpr,
    Stmt,
    TileOpStmt,
    TileZerosExpr,
    UnaryExpr,
)
from lang.diagnostics import DiagnosticBag, FixHint, Span
from lang.ir_m3 import (
    check_barrier_stmt,
    check_for_stmt,
    check_tile_op_stmt,
)
from lang.ir_m4 import (
    check_shared_decl_m4,
    check_simdgroup_load_expr,
    check_simdgroup_op_stmt,
    check_simdgroup_zeros_expr,
    check_tile_op_2d,
    check_tile_zeros_expr,
)
from lang.ir_m5 import (
    check_m5_builtin,
    check_tile_dequant_q4,
)

CONTRACT_PATH = Path(__file__).resolve().parent / "contract" / "v0.2.json"

PRIMITIVE_TYPES = frozenset({"f32", "f16", "bf16", "i32", "u32", "u16", "u8", "i8", "bool"})
FLOAT_TYPES = frozenset({"f32", "f16", "bf16"})
INT_TYPES = frozenset({"i32", "u32", "u16", "u8", "i8"})
UNSIGNED_INT_TYPES = frozenset({"u32", "u16", "u8"})
SIGNED_INT_TYPES = frozenset({"i32", "i8"})
LOW_PREC_FLOAT_TYPES = frozenset({"f16", "bf16"})

# Builtin elementwise functions mapped to Contract v0.2 IR op names + arity
BUILTIN_OPS: dict[str, tuple[str, int, str]] = {
    "exp": ("exp", 1, "float"),
    "log": ("log", 1, "float"),
    "sqrt": ("sqrt", 1, "float"),
    "rsqrt": ("rsqrt", 1, "float"),
    "silu": ("silu", 1, "float"),
    "gelu": ("gelu", 1, "float"),
    "tanh": ("tanh", 1, "float"),
    "max": ("max", 2, "numeric"),
    "min": ("min", 2, "numeric"),
    "select": ("select", 3, "select"),
    "fma": ("fma", 3, "float"),
}

_BINARY_OP_TO_IR: dict[str, str] = {
    "+": "add",
    "-": "sub",
    "*": "mul",
    "/": "div",
    "%": "int_rem",
    "&": "bit_and",
    "|": "bit_or",
    "^": "bit_xor",
    "<<": "shl",
    ">>": "shr_u",
    "==": "cmp_eq",
    "!=": "cmp_ne",
    "<": "cmp_lt",
    "<=": "cmp_le",
    ">": "cmp_gt",
    ">=": "cmp_ge",
}
_BITWISE_BINARY_OPS = frozenset({"&", "|", "^", "<<", ">>"})


@dataclass
class KernelIR:
    """Contract v0.2-conforming Kernel IR plus metadata for MSL codegen."""

    name: str
    params: list[str]
    buffers: list[dict[str, Any]]
    scalars: list[dict[str, Any]]
    grid: dict[str, Any]
    threadgroup: dict[str, Any]
    body: list[dict[str, Any]]
    kind: str  # "elementwise" | "reduction" | "gemm" | "simdgroup" | "qmm"
    type_params: dict[str, str]  # e.g. {"T": "float"}
    dim_bindings: dict[str, tuple[str, int]]  # dim_name -> (buffer_name, axis; negative => from end)
    ast: KernelDecl = field(repr=False)
    queried_numels: tuple[str, ...] = ()
    queried_batches: tuple[str, ...] = ()
    gemm_meta: dict[str, Any] | None = None
    qmm_meta: dict[str, Any] | None = None

    def to_contract_dict(self) -> dict[str, Any]:
        """Serialize strictly to lang/contract/v0.2.json#/ir_schema/kernel_schema."""
        return {
            "name": self.name,
            "params": list(self.params),
            "buffers": [
                {
                    "name": b["name"],
                    "dtype": b["dtype"],
                    "address_space": b["address_space"],
                    "access": b["access"],
                    "rank": b["rank"],
                    "contiguous": b.get("contiguous", True),
                }
                for b in self.buffers
            ],
            "scalars": [
                {
                    "name": s["name"],
                    "dtype": s["dtype"],
                    "compile_time": s.get("compile_time", False),
                }
                for s in self.scalars
            ],
            "grid": dict(self.grid),
            "threadgroup": dict(self.threadgroup),
            "body": list(self.body),
        }


def _closest_match(name: str, choices: set[str] | frozenset[str]) -> str | None:
    matches = difflib.get_close_matches(name, sorted(choices), n=1, cutoff=0.5)
    return matches[0] if matches else None


class _IRLowerer:
    def __init__(
        self,
        decl: KernelDecl,
        diags: DiagnosticBag,
        dtype_specialization: dict[str, str] | None = None,
    ) -> None:
        self.decl = decl
        self.diags = diags
        self.spec = dict(dtype_specialization or {})
        self.type_params: dict[str, str] = {}
        self.buffers: dict[str, BufferParam] = {}
        self.shared_buffers: dict[str, tuple[str, int, str]] = {}
        self.shared_dims: dict[str, tuple[int, ...]] = {}
        self.shared_memory_bytes: int = 0
        self.scalars: dict[str, ScalarParam] = {}
        self.dim_bindings: dict[str, tuple[str, int]] = {}
        self.written_outputs: set[str] = set()
        self.queried_numels: list[str] = []
        self.queried_batches: list[str] = []
        self.has_reduction = False
        self.has_tiled_2d = False
        self.has_gemm = False
        self.has_qmm = False
        self.has_simdgroup_mma = False
        self.gemm_tile_dims: tuple[int, int, int] | None = None
        self.gemm_double_buffered = False
        self.qmm_meta: dict[str, Any] | None = None
        self.ssa_counter = 0
        self.body_ops: list[dict[str, Any]] = []

    def _fresh_ssa(self) -> str:
        name = f"%{self.ssa_counter}"
        self.ssa_counter += 1
        return name

    def _resolve_type(self, type_name: str, span: Span) -> str | None:
        if type_name in PRIMITIVE_TYPES:
            return type_name
        if type_name in self.type_params:
            resolved = self.spec.get(type_name)
            if resolved is not None:
                if resolved not in PRIMITIVE_TYPES:
                    self.diags.error(
                        "KLE0102",
                        f"Invalid specialization dtype {resolved!r} for type parameter '{type_name}'.",
                        span,
                        [FixHint(summary=f"Use one of: {', '.join(sorted(PRIMITIVE_TYPES))}.")],
                    )
                    return None
                constraint = self.type_params[type_name]
                if constraint == "float" and resolved not in FLOAT_TYPES:
                    self.diags.error(
                        "KLE0102",
                        f"Type parameter '{type_name}: float' cannot be specialized to {resolved!r}.",
                        span,
                        [FixHint(summary="Use a floating-point dtype: f32, f16, or bf16.")],
                    )
                    return None
                if constraint == "int" and resolved not in INT_TYPES:
                    self.diags.error(
                        "KLE0102",
                        f"Type parameter '{type_name}: int' cannot be specialized to {resolved!r}.",
                        span,
                        [FixHint(summary="Use an integer dtype: i32, u32, u16, i8, or u8.")],
                    )
                    return None
                return resolved
            # Default concrete IR dtype for generic parameter
            return "i32" if self.type_params[type_name] == "int" else "f32"

        valid = set(PRIMITIVE_TYPES) | set(self.type_params.keys())
        suggestion = _closest_match(type_name, valid)
        hints: list[FixHint | str] = []
        if suggestion:
            hints.append(
                FixHint(
                    summary=f"Did you mean '{suggestion}'?",
                    replacement=suggestion,
                    span=span,
                )
            )
        else:
            hints.append(
                FixHint(summary=f"Valid primitive types are: {', '.join(sorted(PRIMITIVE_TYPES))}.")
            )
        self.diags.error("KLE0102", f"Unknown type '{type_name}'.", span, hints)
        return None

    def lower(self) -> KernelIR | None:
        # 1. Type parameters
        for tp in self.decl.type_params:
            if tp.name in self.type_params or tp.name in PRIMITIVE_TYPES:
                self.diags.error(
                    "KLE0101",
                    f"Duplicate or reserved type parameter name '{tp.name}'.",
                    tp.span,
                    [FixHint(summary="Choose a unique type parameter name such as `T`.")],
                )
                continue
            constraint = tp.constraint or "any"
            if constraint not in ("float", "int", "any"):
                self.diags.error(
                    "KLE0102",
                    f"Unknown type constraint '{constraint}' on '{tp.name}'.",
                    tp.span,
                    [FixHint(summary="Use 'float', 'int', or 'any' as the type constraint.")],
                )
                continue
            self.type_params[tp.name] = constraint

        # 2. Parameters (buffers & scalars)
        ordered_params: list[str] = []
        ir_buffers: list[dict[str, Any]] = []
        ir_scalars: list[dict[str, Any]] = []
        seen_names: set[str] = set()

        has_poly_input = False
        for p in self.decl.params:
            if p.name in seen_names:
                self.diags.error(
                    "KLE0101",
                    f"Duplicate parameter name '{p.name}'.",
                    p.span,
                    [FixHint(summary=f"Rename duplicate parameter '{p.name}'.")],
                )
                continue
            seen_names.add(p.name)
            ordered_params.append(p.name)

            if isinstance(p, BufferParam):
                resolved_dt = self._resolve_type(p.dtype.name, p.dtype.span)
                ellipsis_indices = [i for i, d in enumerate(p.dims) if d.is_ellipsis]
                if len(ellipsis_indices) > 1:
                    self.diags.error(
                        "KLE0113",
                        f"Buffer '{p.name}' cannot contain more than one rank-polymorphic '...' wildcard.",
                        p.dims[ellipsis_indices[1]].span,
                        [FixHint(summary="Use at most one leading '...' in a tensor shape, e.g. `[...]` or `[..., N]`.")],
                    )
                elif len(ellipsis_indices) == 1 and ellipsis_indices[0] != 0:
                    self.diags.error(
                        "KLE0113",
                        f"Rank-polymorphic '...' in buffer '{p.name}' must be the leading dimension (axis 0).",
                        p.dims[ellipsis_indices[0]].span,
                        [FixHint(summary="Place '...' first in the dimension list, e.g. `[...]` or `[..., N]`.")],
                    )
                if len(p.dims) < 1 or len(p.dims) > 4:
                    self.diags.error(
                        "KLE0104",
                        f"Buffer '{p.name}' has unsupported rank {len(p.dims)} (contract allows 1..4).",
                        p.span,
                        [FixHint(summary="Use between 1 and 4 tensor dimensions (including leading '...').")],
                    )
                self.buffers[p.name] = p
                is_poly = p.is_rank_polymorphic and len(ellipsis_indices) == 1 and ellipsis_indices[0] == 0
                trailing_rank = len(p.trailing_dims) if is_poly else 0
                if p.access in ("read", "read_write"):
                    if is_poly:
                        has_poly_input = True
                        for idx, dim in enumerate(p.trailing_dims):
                            neg_axis = idx - trailing_rank
                            if isinstance(dim.value, str) and dim.value not in self.dim_bindings:
                                self.dim_bindings[dim.value] = (p.name, neg_axis)
                    else:
                        for axis, dim in enumerate(p.dims):
                            if not dim.is_ellipsis and isinstance(dim.value, str) and dim.value not in self.dim_bindings:
                                self.dim_bindings[dim.value] = (p.name, axis)
                if resolved_dt is not None:
                    ir_buffers.append(
                        {
                            "name": p.name,
                            "dtype": resolved_dt,
                            "generic_dtype": p.dtype.name,
                            "address_space": "device",
                            "access": p.access,
                            "rank": len(p.dims),
                            "rank_polymorphic": is_poly,
                            "trailing_rank": trailing_rank,
                            "min_rank": max(1, trailing_rank) if is_poly else len(p.dims),
                            "max_rank": 4 if is_poly else len(p.dims),
                            "contiguous": True,
                            "shape": [d.value for d in p.dims],
                        }
                    )
            else:
                resolved_dt = self._resolve_type(p.dtype.name, p.dtype.span)
                self.scalars[p.name] = p
                if resolved_dt is not None:
                    ir_scalars.append(
                        {
                            "name": p.name,
                            "dtype": resolved_dt,
                            "generic_dtype": p.dtype.name,
                            "compile_time": False,
                        }
                    )

        # Verify output buffer symbolic dims (and rank-polymorphic leading shape) are bound by inputs
        for buf in self.buffers.values():
            if buf.access == "write":
                if buf.is_rank_polymorphic and not has_poly_input:
                    self.diags.error(
                        "KLE0111",
                        f"Rank-polymorphic output buffer '{buf.name}' requires at least one rank-polymorphic `in` or `inout` tensor parameter.",
                        buf.span,
                        [
                            FixHint(
                                summary="Declare at least one input tensor with `[...]` or `[..., N]` so the output's leading shape can be inferred."
                            )
                        ],
                    )
                for dim in buf.dims:
                    if not dim.is_ellipsis and isinstance(dim.value, str) and dim.value not in self.dim_bindings:
                        self.diags.error(
                            "KLE0111",
                            f"Output buffer '{buf.name}' references unbound dimension '{dim.value}'.",
                            dim.span,
                            [
                                FixHint(
                                    summary=f"Bind dimension '{dim.value}' in at least one `in` tensor parameter."
                                )
                            ],
                        )

        # 3. Check body statements
        if not self.decl.body:
            self.diags.error(
                "KLE0110",
                f"Kernel '{self.decl.name}' has an empty body.",
                self.decl.span,
                [FixHint(summary="Add a `parallel` block writing to at least one `out` tensor.")],
            )
            return None

        env: dict[str, str] = {}
        for dim_name in self.dim_bindings:
            env[dim_name] = "u32"
        for sc_name, sc in self.scalars.items():
            dt = self._resolve_type(sc.dtype.name, sc.dtype.span)
            if dt is not None:
                env[sc_name] = dt

        parallel_count = 0
        for stmt in self.decl.body:
            if isinstance(stmt, ParallelStmt):
                parallel_count += 1
            self._check_stmt(stmt, env, in_parallel=False)

        if parallel_count == 0:
            self.diags.error(
                "KLE0110",
                f"Kernel '{self.decl.name}' must contain a `parallel` block.",
                self.decl.span,
                [FixHint(summary="Wrap kernel element computation inside `parallel i in 0..N { ... }`.")],
            )
        elif parallel_count > 1:
            self.diags.error(
                "KLE0110",
                f"Kernel '{self.decl.name}' has {parallel_count} top-level `parallel` blocks; M1 supports 1.",
                self.decl.span,
                [FixHint(summary="Combine work into a single `parallel` block.")],
            )

        out_buffers = [b.name for b in self.buffers.values() if b.access == "write"]
        for out_name in out_buffers:
            if out_name not in self.written_outputs:
                self.diags.error(
                    "KLE0110",
                    f"Output buffer '{out_name}' is never written in kernel '{self.decl.name}'.",
                    self.buffers[out_name].span,
                    [FixHint(summary=f"Assign to `{out_name}[...] = ...;` inside the `parallel` block.")],
                )

        if self.diags.has_errors:
            return None

        p_stmt = next(s for s in self.decl.body if isinstance(s, ParallelStmt))
        gemm_meta: dict[str, Any] | None = None
        grid_dims: list[int | str]
        tg_dims: list[int | str]
        if self.has_gemm and self.has_qmm:
            kind = "qmm"
            bm, bn, bk = self.gemm_tile_dims or (64, 64, 32)
            m_lbl = str(self._range_end_label(p_stmt.ranges[0].end)) if len(p_stmt.ranges) >= 1 else "M"
            n_lbl = str(self._range_end_label(p_stmt.ranges[1].end)) if len(p_stmt.ranges) >= 2 else "N"
            grid_dims = [f"ceil({n_lbl} / {bn}) * 128", f"ceil({m_lbl} / {bm})", 1]
            tg_dims = [128, 1, 1]
            gemm_meta = {
                "bm": bm,
                "bn": bn,
                "bk": bk,
                "double_buffered": self.gemm_double_buffered,
            }
        elif self.has_gemm:
            kind = "gemm"
            bm, bn, bk = self.gemm_tile_dims or (64, 64, 32)
            m_lbl = str(self._range_end_label(p_stmt.ranges[0].end)) if len(p_stmt.ranges) >= 1 else "M"
            n_lbl = str(self._range_end_label(p_stmt.ranges[1].end)) if len(p_stmt.ranges) >= 2 else "N"
            grid_dims = [f"ceil({n_lbl} / {bn}) * 128", f"ceil({m_lbl} / {bm})", 1]
            tg_dims = [128, 1, 1]
            gemm_meta = {
                "bm": bm,
                "bn": bn,
                "bk": bk,
                "double_buffered": self.gemm_double_buffered,
            }
        elif self.has_simdgroup_mma:
            kind = "simdgroup"
            if len(p_stmt.ranges) >= 2:
                r0 = str(self._range_end_label(p_stmt.ranges[0].end))
                r1 = str(self._range_end_label(p_stmt.ranges[1].end))
                t0 = p_stmt.tile_sizes[0] or 8
                t1 = p_stmt.tile_sizes[1] or 8
                grid_dims = [f"ceil({r1} / {t1}) * 32", f"ceil({r0} / {t0})", 1]
            else:
                r0 = str(self._range_end_label(p_stmt.ranges[0].end))
                t0 = p_stmt.tile_sizes[0] or 8
                grid_dims = [f"ceil({r0} / {t0}) * 32", 1, 1]
            tg_dims = [32, 1, 1]
        elif self.has_reduction or self.has_tiled_2d:
            kind = "reduction"
            outer = " * ".join(str(self._range_end_label(r.end)) for r in p_stmt.ranges)
            grid_dims = [f"{outer} * 256", 1, 1]
            tg_dims = [256, 1, 1]
        else:
            kind = "elementwise"
            if len(p_stmt.ranges) == 1:
                grid_dims = [self._range_end_label(p_stmt.ranges[0].end), 1, 1]
            else:
                parts = [self._range_end_label(r.end) for r in p_stmt.ranges]
                grid_dims = [" * ".join(parts), 1, 1]
            tg_dims = [256, 1, 1]

        ir = KernelIR(
            name=self.decl.name,
            params=ordered_params,
            buffers=ir_buffers,
            scalars=ir_scalars,
            grid={"mode": "threads", "dims": grid_dims},
            threadgroup={
                "dims": tg_dims,
                "simdgroup_width": 32,
                "shared_memory_bytes": self.shared_memory_bytes,
            },
            body=self.body_ops,
            kind=kind,
            type_params=self.type_params,
            dim_bindings=self.dim_bindings,
            ast=self.decl,
            queried_numels=tuple(self.queried_numels),
            queried_batches=tuple(self.queried_batches),
            gemm_meta=gemm_meta,
            qmm_meta=self.qmm_meta,
        )
        validate_kernel_ir(ir.to_contract_dict())
        return ir

    def _range_end_label(self, expr: Expr) -> str | int:
        if isinstance(expr, IdentExpr):
            return expr.name
        if isinstance(expr, NumberLit) and not expr.is_float:
            return int(expr.value)
        if (
            isinstance(expr, CallExpr)
            and expr.callee in ("numel", "batch")
            and len(expr.args) == 1
            and isinstance(expr.args[0], IdentExpr)
        ):
            return f"{expr.callee}({expr.args[0].name})"
        return "N"

    def _check_stmt(self, stmt: Stmt, env: dict[str, str], *, in_parallel: bool) -> None:
        if isinstance(stmt, ParallelStmt):
            if in_parallel:
                self.diags.error(
                    "KLE0110",
                    "Nested `parallel` blocks are not supported; use `parallel (r, c) in (0..M, 0..N)` or `reduce_sum`.",
                    stmt.span,
                    [FixHint(summary="Use multi-dimensional `parallel (r, c) in (0..M, 0..N)` or a reduction op.")],
                )
                return
            if len(stmt.vars) != len(stmt.ranges):
                self.diags.error(
                    "KLE0104",
                    f"Parallel variable count ({len(stmt.vars)}) does not match range count ({len(stmt.ranges)}).",
                    stmt.span,
                    [FixHint(summary="Match the number of loop variables and ranges in `parallel`.")],
                )
                return
            child_env = dict(env)
            range_labels: list[str] = []
            for idx_r, (v, vspan, rng) in enumerate(zip(stmt.vars, stmt.var_spans, stmt.ranges)):
                self._check_expr(rng.start, env, expected="u32")
                self._check_expr(rng.end, env, expected="u32")
                tsz = stmt.tile_sizes[idx_r] if idx_r < len(stmt.tile_sizes) else None
                if tsz is not None and tsz <= 0:
                    self.diags.error(
                        "KLE0112",
                        f"`parallel` tile size must be positive, got {tsz}.",
                        rng.span,
                        [FixHint(summary="Specify a positive tile size, e.g. `tile(0..M, 64)`.")],
                    )
                if v in child_env:
                    self.diags.error(
                        "KLE0101",
                        f"Loop variable '{v}' shadows an existing variable or dimension.",
                        vspan,
                        [FixHint(summary=f"Choose a fresh loop index name instead of '{v}'.")],
                    )
                child_env[v] = "u32"
                range_labels.append(str(self._range_end_label(rng.end)))
            p_attrs: dict[str, Any] = {"bounds": range_labels}
            if any(t is not None for t in stmt.tile_sizes):
                p_attrs["tile_sizes"] = list(stmt.tile_sizes)
            self.body_ops.append(
                {
                    "op": "parallel_begin",
                    "args": list(stmt.vars),
                    "attrs": p_attrs,
                }
            )
            for inner in stmt.body:
                self._check_stmt(inner, child_env, in_parallel=True)
            self.body_ops.append({"op": "parallel_end", "args": list(stmt.vars), "attrs": {}})
            return

        if isinstance(stmt, LetStmt):
            if stmt.name in env:
                self.diags.error(
                    "KLE0101",
                    f"Variable '{stmt.name}' is already defined in this scope.",
                    stmt.name_span,
                    [FixHint(summary=f"Use a distinct SSA variable name instead of '{stmt.name}'.")],
                )
                return
            declared_dt: str | None = None
            if stmt.dtype is not None:
                declared_dt = self._resolve_type(stmt.dtype.name, stmt.dtype.span)
            val_ssa, val_dt = self._check_expr(stmt.value, env, expected=declared_dt)
            if declared_dt is not None and val_dt is not None and declared_dt != val_dt:
                self.diags.error(
                    "KLE0106",
                    f"Type mismatch in `let {stmt.name}: {declared_dt}`: initializer has type '{val_dt}'.",
                    stmt.span,
                    [
                        FixHint(
                            summary=f"Insert an explicit `cast<{declared_dt}>(...)` or change the type annotation to `{val_dt}`."
                        )
                    ],
                )
            final_dt = declared_dt or val_dt or "f32"
            env[stmt.name] = final_dt
            if val_ssa is not None:
                ir_dt = final_dt
                if final_dt.startswith("tile_acc<") or final_dt.startswith("sg_mat<"):
                    ir_dt = final_dt.split("<", 1)[1].split(",", 1)[0]
                self.body_ops.append(
                    {"dst": stmt.name, "op": "let", "args": [val_ssa], "attrs": {}, "dtype": ir_dt}
                )
            return

        if isinstance(stmt, SharedDecl):
            check_shared_decl_m4(self, stmt, env, in_parallel=in_parallel)
            return

        if isinstance(stmt, BarrierStmt):
            check_barrier_stmt(self, stmt, in_parallel=in_parallel)
            return

        if isinstance(stmt, ForStmt):
            check_for_stmt(self, stmt, env, in_parallel=in_parallel)
            return

        if isinstance(stmt, TileOpStmt):
            if check_tile_dequant_q4(self, stmt, env, in_parallel=in_parallel):
                return
            if not in_parallel:
                check_tile_op_stmt(self, stmt, env, in_parallel=in_parallel)
                return
            if not check_tile_op_2d(self, stmt, env):
                check_tile_op_stmt(self, stmt, env, in_parallel=in_parallel)
            return

        if isinstance(stmt, SimdgroupOpStmt):
            check_simdgroup_op_stmt(self, stmt, env, in_parallel=in_parallel)
            return

        if isinstance(stmt, AssignStmt):
            if stmt.target in self.shared_buffers:
                sh_dt, _, sh_gen = self.shared_buffers[stmt.target]
                sh_dims = self.shared_dims.get(stmt.target, (1,))
                if len(stmt.indices) not in (1, len(sh_dims)):
                    self.diags.error(
                        "KLE0104",
                        f"Shared buffer '{stmt.target}' has rank {len(sh_dims)}, got {len(stmt.indices)} indices.",
                        stmt.span,
                        [FixHint(summary=f"Index '{stmt.target}' with {len(sh_dims)} coordinate(s).")],
                    )
                    return
                idx_ssas: list[str] = []
                for idx_e in stmt.indices:
                    issa, _ = self._check_expr(idx_e, env, expected="u32")
                    if issa is not None:
                        idx_ssas.append(issa)
                val_ssa, val_dt = self._check_expr(stmt.value, env, expected=sh_dt)
                if val_dt is not None and val_dt != sh_dt:
                    self.diags.error(
                        "KLE0106",
                        f"Cannot assign '{val_dt}' to shared buffer '{stmt.target}' of type '{sh_dt}'.",
                        stmt.span,
                        [FixHint(summary=f"Wrap value in `cast<{sh_gen}>(...)`.")],
                    )
                if idx_ssas and val_ssa is not None:
                    self.body_ops.append(
                        {"op": "tg_store", "args": [stmt.target, idx_ssas[-1], val_ssa], "attrs": {"vec_width": 1}, "dtype": sh_dt}
                    )
                return
            buf = self.buffers.get(stmt.target)
            if buf is None:
                suggestion = _closest_match(stmt.target, set(self.buffers.keys()))
                hints = (
                    [FixHint(summary=f"Did you mean buffer '{suggestion}'?", replacement=suggestion, span=stmt.target_span)]
                    if suggestion
                    else [FixHint(summary="Assign only to declared `out` or `inout` tensor parameters.")]
                )
                self.diags.error("KLE0103", f"Unknown output buffer '{stmt.target}'.", stmt.target_span, hints)
                return
            if buf.access == "read":
                self.diags.error(
                    "KLE0105",
                    f"Cannot write to read-only `in` buffer '{buf.name}'.",
                    stmt.target_span,
                    [FixHint(summary=f"Change parameter '{buf.name}' to `out` or `inout`, or write to an output tensor.")],
                )
                return
            if len(stmt.indices) != len(buf.dims):
                if buf.is_rank_polymorphic:
                    shape_desc = ", ".join(str(d.value) for d in buf.dims)
                    idx_hint = (
                        f"Index '{buf.name}' (`[...]`) with 1 flat coordinate, e.g. `{buf.name}[i]`."
                        if len(buf.dims) == 1
                        else f"Index '{buf.name}' (`[{shape_desc}]`) with {len(buf.dims)} coordinates (1 collapsed batch index + {len(buf.trailing_dims)} trailing index(es))."
                    )
                    self.diags.error(
                        "KLE0104",
                        f"Rank-polymorphic buffer '{buf.name}' (`[{shape_desc}]`) expects {len(buf.dims)} index expression(s), but assignment uses {len(stmt.indices)}.",
                        stmt.span,
                        [FixHint(summary=idx_hint)],
                    )
                else:
                    self.diags.error(
                        "KLE0104",
                        f"Buffer '{buf.name}' has rank {len(buf.dims)}, but assignment uses {len(stmt.indices)} indices.",
                        stmt.span,
                        [FixHint(summary=f"Index '{buf.name}' with exactly {len(buf.dims)} coordinate(s).")],
                    )
            idx_ssas: list[str] = []
            for idx_e in stmt.indices:
                issa, _ = self._check_expr(idx_e, env, expected="u32")
                if issa is not None:
                    idx_ssas.append(issa)

            buf_dt = self._resolve_type(buf.dtype.name, buf.dtype.span)
            val_ssa, val_dt = self._check_expr(stmt.value, env, expected=buf_dt)
            if buf_dt is not None and val_dt is not None and buf_dt != val_dt:
                self.diags.error(
                    "KLE0106",
                    f"Cannot assign value of type '{val_dt}' to buffer '{buf.name}' of element type '{buf_dt}'.",
                    stmt.span,
                    [FixHint(summary=f"Wrap the right-hand side in `cast<{buf.dtype.name}>(...)`.")],
                )
            self.written_outputs.add(buf.name)
            if val_ssa is not None and buf_dt is not None:
                self.body_ops.append(
                    {
                        "op": "store",
                        "args": [buf.name, *idx_ssas, val_ssa],
                        "attrs": {"rank": len(buf.dims)},
                        "dtype": buf_dt,
                    }
                )
            return

        if isinstance(stmt, IfStmt):
            cond_ssa, cond_dt = self._check_expr(stmt.cond, env, expected="bool")
            if cond_dt is not None and cond_dt != "bool":
                self.diags.error(
                    "KLE0106",
                    f"`if` condition must have type 'bool', got '{cond_dt}'.",
                    stmt.cond.span,
                    [FixHint(summary="Use a comparison operator (`<`, `<=`, `==`, etc.) as the condition.")],
                )
            self.body_ops.append({"op": "if_begin", "args": [cond_ssa or "cond"], "attrs": {}})
            then_env = dict(env)
            for s in stmt.then_body:
                self._check_stmt(s, then_env, in_parallel=in_parallel)
            if stmt.else_body:
                self.body_ops.append({"op": "else", "args": [], "attrs": {}})
                else_env = dict(env)
                for s in stmt.else_body:
                    self._check_stmt(s, else_env, in_parallel=in_parallel)
            self.body_ops.append({"op": "if_end", "args": [], "attrs": {}})

    def _check_expr(
        self,
        expr: Expr,
        env: dict[str, str],
        *,
        expected: str | None = None,
    ) -> tuple[str | None, str | None]:
        if isinstance(expr, NumberLit):
            if expr.is_float:
                dt = expected if expected in FLOAT_TYPES else "f32"
            else:
                if expected in INT_TYPES:
                    dt = expected
                elif expected in FLOAT_TYPES:
                    dt = expected
                else:
                    dt = "i32"
            dst = self._fresh_ssa()
            self.body_ops.append(
                {"dst": dst, "op": "const", "args": [expr.value], "attrs": {}, "dtype": dt}
            )
            return dst, dt

        if isinstance(expr, BoolLit):
            dst = self._fresh_ssa()
            self.body_ops.append(
                {"dst": dst, "op": "const", "args": [expr.value], "attrs": {}, "dtype": "bool"}
            )
            return dst, "bool"

        if isinstance(expr, IdentExpr):
            if expr.name in env:
                return expr.name, env[expr.name]
            if expr.name in self.buffers:
                self.diags.error(
                    "KLE0104",
                    f"Buffer '{expr.name}' must be indexed with `[...]` before use as a value.",
                    expr.span,
                    [FixHint(summary=f"Index buffer '{expr.name}', e.g. `{expr.name}[i]`.")],
                )
                return None, None
            suggestion = _closest_match(expr.name, set(env.keys()) | set(self.buffers.keys()))
            hints = (
                [FixHint(summary=f"Did you mean '{suggestion}'?", replacement=suggestion, span=expr.span)]
                if suggestion
                else [FixHint(summary=f"Declare '{expr.name}' via `let` or as a parameter/dimension.")]
            )
            self.diags.error("KLE0103", f"Undefined identifier '{expr.name}'.", expr.span, hints)
            return None, None

        if isinstance(expr, IndexExpr):
            if expr.target in self.shared_buffers:
                sh_dt, _, _ = self.shared_buffers[expr.target]
                sh_dims = self.shared_dims.get(expr.target, (1,))
                if len(expr.indices) not in (1, len(sh_dims)):
                    self.diags.error(
                        "KLE0104",
                        f"Shared buffer '{expr.target}' has rank {len(sh_dims)}, got {len(expr.indices)} indices.",
                        expr.span,
                        [FixHint(summary=f"Index '{expr.target}' with {len(sh_dims)} coordinate(s).")],
                    )
                    return None, None
                idx_ssa = "0"
                for idx_e in expr.indices:
                    issa, _ = self._check_expr(idx_e, env, expected="u32")
                    if issa is not None:
                        idx_ssa = issa
                dst = self._fresh_ssa()
                self.body_ops.append(
                    {"dst": dst, "op": "tg_load", "args": [expr.target, idx_ssa], "attrs": {"vec_width": 1}, "dtype": sh_dt}
                )
                return dst, sh_dt
            buf = self.buffers.get(expr.target)
            if buf is None:
                suggestion = _closest_match(expr.target, set(self.buffers.keys()))
                hints = (
                    [FixHint(summary=f"Did you mean '{suggestion}'?", replacement=suggestion, span=expr.span)]
                    if suggestion
                    else [FixHint(summary="Index only declared tensor buffer parameters.")]
                )
                self.diags.error("KLE0103", f"Unknown buffer '{expr.target}'.", expr.span, hints)
                return None, None
            if buf.access == "write":
                self.diags.error(
                    "KLE0105",
                    f"Cannot read from write-only `out` buffer '{buf.name}'.",
                    expr.span,
                    [FixHint(summary=f"Change '{buf.name}' to `inout` if you need both reads and writes.")],
                )
                return None, None
            if len(expr.indices) != len(buf.dims):
                if buf.is_rank_polymorphic:
                    shape_desc = ", ".join(str(d.value) for d in buf.dims)
                    idx_hint = (
                        f"Index '{buf.name}' (`[...]`) with 1 flat coordinate, e.g. `{buf.name}[i]`."
                        if len(buf.dims) == 1
                        else f"Index '{buf.name}' (`[{shape_desc}]`) with {len(buf.dims)} coordinates (1 collapsed batch index + {len(buf.trailing_dims)} trailing index(es))."
                    )
                    self.diags.error(
                        "KLE0104",
                        f"Rank-polymorphic buffer '{buf.name}' (`[{shape_desc}]`) expects {len(buf.dims)} index expression(s), but read uses {len(expr.indices)}.",
                        expr.span,
                        [FixHint(summary=idx_hint)],
                    )
                else:
                    self.diags.error(
                        "KLE0104",
                        f"Buffer '{buf.name}' has rank {len(buf.dims)}, but read uses {len(expr.indices)} indices.",
                        expr.span,
                        [FixHint(summary=f"Provide exactly {len(buf.dims)} index expression(s) for '{buf.name}'.")],
                    )
            idx_ssas: list[str] = []
            for idx_e in expr.indices:
                issa, _ = self._check_expr(idx_e, env, expected="u32")
                if issa is not None:
                    idx_ssas.append(issa)
            dt = self._resolve_type(buf.dtype.name, buf.dtype.span)
            dst = self._fresh_ssa()
            if dt is not None:
                self.body_ops.append(
                    {
                        "dst": dst,
                        "op": "load",
                        "args": [buf.name, *idx_ssas],
                        "attrs": {"rank": len(buf.dims)},
                        "dtype": dt,
                    }
                )
            return dst, dt

        if isinstance(expr, UnaryExpr):
            sub_ssa, sub_dt = self._check_expr(expr.operand, env, expected=expected)
            if sub_dt is None:
                return None, None
            if expr.op == "!" and sub_dt != "bool":
                self.diags.error(
                    "KLE0106",
                    f"Logical negation '!' requires 'bool', got '{sub_dt}'.",
                    expr.span,
                    [FixHint(summary="Apply '!' only to boolean comparison expressions.")],
                )
                return None, None
            if expr.op == "~" and sub_dt not in INT_TYPES:
                self.diags.error(
                    "KLE0106",
                    f"Bitwise NOT '~' requires an integer type, got '{sub_dt}'.",
                    expr.span,
                    [FixHint(summary="Apply '~' only to integer operands (u32, u16, u8, i32, i8).")],
                )
                return None, None
            if expr.op == "-" and sub_dt in ("u32", "u16", "u8", "bool"):
                self.diags.error(
                    "KLE0106",
                    f"Unary '-' is invalid for unsigned/bool type '{sub_dt}'.",
                    expr.span,
                    [FixHint(summary="Cast to a signed or floating-point type first, e.g. `cast<f32>(...)`.")],
                )
                return None, None
            dst = self._fresh_ssa()
            ir_op = "neg" if expr.op == "-" else ("bit_not" if expr.op == "~" else "not")
            self.body_ops.append(
                {"dst": dst, "op": ir_op, "args": [sub_ssa], "attrs": {}, "dtype": sub_dt}
            )
            return dst, sub_dt

        if isinstance(expr, BinaryExpr):
            l_ssa, l_dt = self._check_expr(expr.left, env, expected=expected)
            r_exp = "u32" if expr.op in ("<<", ">>") else (l_dt or expected)
            r_ssa, r_dt = self._check_expr(expr.right, env, expected=r_exp)
            if l_dt is None or r_dt is None:
                return None, None
            if expr.op in _BITWISE_BINARY_OPS:
                if l_dt not in INT_TYPES:
                    self.diags.error(
                        "KLE0106",
                        f"Bitwise operator '{expr.op}' requires integer operands, got '{l_dt}'.",
                        expr.left.span,
                        [FixHint(summary=f"Cast operands to an integer type (e.g. `u32`) before '{expr.op}'.")],
                    )
                    return None, None
                if expr.op in ("<<", ">>"):
                    if r_dt not in INT_TYPES:
                        self.diags.error(
                            "KLE0106",
                            f"Shift amount for '{expr.op}' must be an integer type, got '{r_dt}'.",
                            expr.right.span,
                            [FixHint(summary="Use an integer shift count (e.g. `u32` or integer literal).")],
                        )
                        return None, None
                elif l_dt != r_dt:
                    self.diags.error(
                        "KLE0106",
                        f"Type mismatch in bitwise '{expr.op}': left is '{l_dt}', right is '{r_dt}'.",
                        expr.span,
                        [FixHint(summary=f"Insert an explicit `cast<{l_dt}>(...)` so both operands share one integer type.")],
                    )
                    return None, None
                ir_op = _BINARY_OP_TO_IR[expr.op]
                if expr.op == ">>":
                    ir_op = "shr_u" if l_dt in UNSIGNED_INT_TYPES else "shr_s"
                dst = self._fresh_ssa()
                self.body_ops.append(
                    {"dst": dst, "op": ir_op, "args": [l_ssa, r_ssa], "attrs": {}, "dtype": l_dt}
                )
                return dst, l_dt
            if l_dt != r_dt:
                self.diags.error(
                    "KLE0106",
                    f"Type mismatch in binary '{expr.op}': left is '{l_dt}', right is '{r_dt}'.",
                    expr.span,
                    [FixHint(summary=f"Insert an explicit `cast<{l_dt}>(...)` so both operands share one type.")],
                )
                return None, None
            if expr.op == "%" and l_dt not in INT_TYPES:
                self.diags.error(
                    "KLE0106",
                    f"Remainder '%' is only valid for integer types, got '{l_dt}'.",
                    expr.span,
                    [FixHint(summary="Cast operands to `i32` or `u32` before `%`.")],
                )
                return None, None
            out_dt = "bool" if expr.op in ("==", "!=", "<", "<=", ">", ">=") else l_dt
            ir_op = "int_div" if (expr.op == "/" and l_dt in INT_TYPES) else _BINARY_OP_TO_IR[expr.op]
            dst = self._fresh_ssa()
            self.body_ops.append(
                {
                    "dst": dst,
                    "op": ir_op,
                    "args": [l_ssa, r_ssa],
                    "attrs": {},
                    "dtype": out_dt,
                }
            )
            return dst, out_dt

        if isinstance(expr, CastExpr):
            target_dt = self._resolve_type(expr.target_type.name, expr.target_type.span)
            sub_ssa, sub_dt = self._check_expr(expr.expr, env)
            if target_dt is None or sub_dt is None:
                return None, None
            dst = self._fresh_ssa()
            self.body_ops.append(
                {
                    "dst": dst,
                    "op": "cast",
                    "args": [sub_ssa],
                    "attrs": {"to": target_dt},
                    "dtype": target_dt,
                }
            )
            return dst, target_dt

        if isinstance(expr, CallExpr):
            if expr.callee in ("numel", "batch"):
                if len(expr.args) != 1:
                    self.diags.error(
                        "KLE0108",
                        f"Shape query '{expr.callee}' expects 1 tensor buffer argument, got {len(expr.args)}.",
                        expr.span,
                        [FixHint(summary=f"Pass a single `in` tensor parameter name, e.g. `{expr.callee}(x)`.")],
                    )
                    return None, None
                arg = expr.args[0]
                if not isinstance(arg, IdentExpr) or arg.name not in self.buffers:
                    self.diags.error(
                        "KLE0103",
                        f"`{expr.callee}(...)` argument must be a declared tensor buffer parameter.",
                        arg.span,
                        [FixHint(summary=f"Pass an `in` or `inout` tensor parameter name to `{expr.callee}(...)`.")],
                    )
                    return None, None
                buf = self.buffers[arg.name]
                if buf.access == "write":
                    self.diags.error(
                        "KLE0105",
                        f"Cannot query `{expr.callee}({buf.name})` on write-only `out` buffer '{buf.name}'.",
                        arg.span,
                        [FixHint(summary=f"Query `{expr.callee}(...)` on an `in` or `inout` tensor parameter instead.")],
                    )
                    return None, None
                if expr.callee == "batch" and not buf.is_rank_polymorphic:
                    self.diags.error(
                        "KLE0113",
                        f"`batch({buf.name})` is only valid on rank-polymorphic buffers (`[...]` or `[..., N]`).",
                        expr.span,
                        [
                            FixHint(
                                summary=f"Use `numel({buf.name})` or the explicit leading dimension for fixed-rank buffer '{buf.name}'."
                            )
                        ],
                    )
                    return None, None
                dst = self._fresh_ssa()
                if expr.callee == "numel":
                    if buf.name not in self.queried_numels:
                        self.queried_numels.append(buf.name)
                    self.body_ops.append(
                        {"dst": dst, "op": "buf_numel", "args": [buf.name], "attrs": {}, "dtype": "u32"}
                    )
                else:
                    if buf.name not in self.queried_batches:
                        self.queried_batches.append(buf.name)
                    self.body_ops.append(
                        {
                            "dst": dst,
                            "op": "buf_batch",
                            "args": [buf.name],
                            "attrs": {"trailing_rank": len(buf.trailing_dims)},
                            "dtype": "u32",
                        }
                    )
                return dst, "u32"

            m5_res = check_m5_builtin(self, expr, env, expected=expected)
            if m5_res is not None:
                return m5_res

            spec = BUILTIN_OPS.get(expr.callee)
            if spec is None:
                known = set(BUILTIN_OPS.keys()) | {"numel", "batch", "unpack_u4", "unpack_bits", "dequant_affine", "popcount"}
                suggestion = _closest_match(expr.callee, known)
                hints = (
                    [FixHint(summary=f"Did you mean builtin '{suggestion}'?", replacement=suggestion, span=expr.span)]
                    if suggestion
                    else [FixHint(summary=f"Supported builtins: {', '.join(sorted(known))}.")]
                )
                self.diags.error("KLE0107", f"Unknown builtin function '{expr.callee}'.", expr.span, hints)
                return None, None
            ir_op, arity, kind = spec
            if len(expr.args) != arity:
                self.diags.error(
                    "KLE0108",
                    f"Builtin '{expr.callee}' expects {arity} argument(s), got {len(expr.args)}.",
                    expr.span,
                    [FixHint(summary=f"Pass exactly {arity} argument(s) to `{expr.callee}(...)`.")],
                )
                return None, None
            arg_ssas: list[str] = []
            arg_dts: list[str] = []
            for idx, arg in enumerate(expr.args):
                exp = "bool" if (kind == "select" and idx == 0) else (arg_dts[-1] if arg_dts and kind != "select" else expected)
                assa, adt = self._check_expr(arg, env, expected=exp)
                if assa is None or adt is None:
                    return None, None
                arg_ssas.append(assa)
                arg_dts.append(adt)
            if kind == "select":
                if arg_dts[0] != "bool":
                    self.diags.error(
                        "KLE0106",
                        f"`select` condition must be 'bool', got '{arg_dts[0]}'.",
                        expr.args[0].span,
                        [FixHint(summary="Pass a boolean condition as the first argument to `select(cond, a, b)`.")],
                    )
                    return None, None
                if arg_dts[1] != arg_dts[2]:
                    self.diags.error(
                        "KLE0106",
                        f"`select` branch types must match, got '{arg_dts[1]}' and '{arg_dts[2]}'.",
                        expr.span,
                        [FixHint(summary="Cast both branch values to the same type.")],
                    )
                    return None, None
                out_dt = arg_dts[1]
            else:
                out_dt = arg_dts[0]
                if kind == "float" and out_dt not in FLOAT_TYPES:
                    self.diags.error(
                        "KLE0106",
                        f"Builtin '{expr.callee}' requires a floating-point type, got '{out_dt}'.",
                        expr.span,
                        [FixHint(summary=f"Cast input to `f32`, e.g. `{expr.callee}(cast<f32>(x))`.")],
                    )
                    return None, None
                if any(dt != out_dt for dt in arg_dts[1:]):
                    self.diags.error(
                        "KLE0106",
                        f"All arguments to '{expr.callee}' must share the same type, got {arg_dts}.",
                        expr.span,
                        [FixHint(summary=f"Cast arguments explicitly to `{out_dt}`.")],
                    )
                    return None, None
            attrs: dict[str, Any] = {"approx": "tanh"} if ir_op == "gelu" else {}
            dst = self._fresh_ssa()
            self.body_ops.append(
                {"dst": dst, "op": ir_op, "args": arg_ssas, "attrs": attrs, "dtype": out_dt}
            )
            return dst, out_dt

        if isinstance(expr, ReduceExpr):
            self.has_reduction = True
            self._check_expr(expr.iter_range.start, env, expected="u32")
            self._check_expr(expr.iter_range.end, env, expected="u32")

            if expr.acc_dtype is not None:
                acc_dt = self._resolve_type(expr.acc_dtype.name, expr.acc_dtype.span)
            else:
                acc_dt = "f32"

            if acc_dt in LOW_PREC_FLOAT_TYPES and expr.op == "reduce_sum":
                self.diags.error(
                    "KLE0109",
                    f"Contract v0.2 forbids low-precision accumulator '{acc_dt}' in `{expr.op}`; reductions must accumulate in f32.",
                    expr.acc_dtype.span if expr.acc_dtype is not None else expr.span,
                    [
                        FixHint(
                            summary="Accumulate in f32 using `reduce_sum<f32>(...)`.",
                            replacement="f32",
                            span=expr.acc_dtype.span if expr.acc_dtype is not None else expr.span,
                        )
                    ],
                )
                return None, None

            red_env = dict(env)
            if expr.iter_var in red_env:
                self.diags.error(
                    "KLE0101",
                    f"Reduction index variable '{expr.iter_var}' shadows an existing variable.",
                    expr.iter_span,
                    [FixHint(summary=f"Choose a fresh reduction index name instead of '{expr.iter_var}'.")],
                )
            red_env[expr.iter_var] = "u32"

            for st in expr.body_stmts:
                self._check_stmt(st, red_env, in_parallel=True)
            yield_ssa, yield_dt = self._check_expr(expr.yield_expr, red_env, expected=acc_dt)
            if acc_dt is None or yield_dt is None:
                return None, None
            if yield_dt != acc_dt:
                self.diags.error(
                    "KLE0106",
                    f"`{expr.op}<{acc_dt}>` body yields '{yield_dt}', expected '{acc_dt}'.",
                    expr.yield_expr.span,
                    [FixHint(summary=f"Wrap the reduction body expression in `cast<{acc_dt}>(...)`.")],
                )
                return None, None

            dst = self._fresh_ssa()
            self.body_ops.append(
                {
                    "dst": dst,
                    "op": expr.op,
                    "args": [yield_ssa],
                    "attrs": {
                        "axis": -1,
                        "acc_dtype": acc_dt,
                        "iter_var": expr.iter_var,
                        "bound": self._range_end_label(expr.iter_range.end),
                    },
                    "dtype": acc_dt,
                }
            )
            return dst, acc_dt

        if isinstance(expr, TileZerosExpr):
            return check_tile_zeros_expr(self, expr)

        if isinstance(expr, SimdgroupZerosExpr):
            return check_simdgroup_zeros_expr(self, expr)

        if isinstance(expr, SimdgroupLoadExpr):
            return check_simdgroup_load_expr(self, expr, env)

        return None, None


def validate_kernel_ir(ir_dict: dict[str, Any]) -> None:
    """Validate an IR dict against lang/contract/v0.2.json#/ir_schema/kernel_schema."""
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    schema = contract["ir_schema"]["kernel_schema"]
    for req in schema["required"]:
        if req not in ir_dict:
            raise ValueError(f"Kernel IR missing required key {req!r}")
    for buf in ir_dict["buffers"]:
        for key in ("name", "dtype", "address_space", "access", "rank"):
            if key not in buf:
                raise ValueError(f"Kernel IR buffer missing required key {key!r}")
        if buf["dtype"] not in PRIMITIVE_TYPES:
            raise ValueError(f"Kernel IR buffer dtype invalid: {buf['dtype']!r}")
        if not (1 <= int(buf["rank"]) <= 4):
            raise ValueError(f"Kernel IR buffer rank out of range: {buf['rank']!r}")
    for sc in ir_dict["scalars"]:
        if sc["dtype"] not in PRIMITIVE_TYPES:
            raise ValueError(f"Kernel IR scalar dtype invalid: {sc['dtype']!r}")
    if ir_dict["grid"]["mode"] not in ("threads", "threadgroups"):
        raise ValueError(f"Kernel IR grid.mode invalid: {ir_dict['grid']['mode']!r}")
    if len(ir_dict["grid"]["dims"]) != 3 or len(ir_dict["threadgroup"]["dims"]) != 3:
        raise ValueError("Kernel IR grid.dims and threadgroup.dims must have length 3")
    if ir_dict["threadgroup"].get("simdgroup_width") != 32:
        raise ValueError("Kernel IR threadgroup.simdgroup_width must be 32")
    for idx, op in enumerate(ir_dict["body"]):
        if not isinstance(op, dict) or "op" not in op:
            raise ValueError(f"Kernel IR body[{idx}] missing 'op'")
        if "dtype" in op and op["dtype"] not in PRIMITIVE_TYPES:
            raise ValueError(f"Kernel IR body[{idx}].dtype invalid: {op['dtype']!r}")


def lower_to_ir(
    decl: KernelDecl,
    diags: DiagnosticBag,
    *,
    dtype_specialization: dict[str, str] | None = None,
) -> KernelIR | None:
    """Type-check and lower a parsed KernelDecl into Contract v0.2 KernelIR."""
    lowerer = _IRLowerer(decl, diags, dtype_specialization=dtype_specialization)
    return lowerer.lower()
