"""AST node definitions for kernel-lang (.x source files)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union

from lang.diagnostics import Span


@dataclass(frozen=True)
class TypeParam:
    name: str
    constraint: str | None  # "float", "int", "any", or None
    span: Span


@dataclass(frozen=True)
class TypeRef:
    name: str
    span: Span


@dataclass(frozen=True)
class DimExpr:
    value: int | str
    span: Span
    is_ellipsis: bool = False


@dataclass(frozen=True)
class BufferParam:
    name: str
    access: str  # "read" ("in"), "write" ("out"), "read_write" ("inout")
    dtype: TypeRef
    dims: tuple[DimExpr, ...]
    span: Span

    @property
    def is_rank_polymorphic(self) -> bool:
        return any(d.is_ellipsis for d in self.dims)

    @property
    def trailing_dims(self) -> tuple[DimExpr, ...]:
        if self.dims and self.dims[0].is_ellipsis:
            return self.dims[1:]
        return ()

    @property
    def effective_rank(self) -> int:
        return len(self.dims)


@dataclass(frozen=True)
class ScalarParam:
    name: str
    dtype: TypeRef
    span: Span


Param = Union[BufferParam, ScalarParam]


@dataclass(frozen=True)
class NumberLit:
    value: int | float
    is_float: bool
    raw: str
    span: Span


@dataclass(frozen=True)
class BoolLit:
    value: bool
    span: Span


@dataclass(frozen=True)
class IdentExpr:
    name: str
    span: Span


@dataclass(frozen=True)
class IndexExpr:
    target: str
    indices: tuple[Expr, ...]
    span: Span


@dataclass(frozen=True)
class UnaryExpr:
    op: str  # "-", "!", "~"
    operand: Expr
    span: Span


@dataclass(frozen=True)
class BinaryExpr:
    op: str  # "+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>", "==", "!=", "<", "<=", ">", ">="
    left: Expr
    right: Expr
    span: Span


@dataclass(frozen=True)
class CastExpr:
    target_type: TypeRef
    expr: Expr
    span: Span


@dataclass(frozen=True)
class CallExpr:
    callee: str
    args: tuple[Expr, ...]
    span: Span


@dataclass(frozen=True)
class RangeExpr:
    start: Expr
    end: Expr
    span: Span


@dataclass(frozen=True)
class ReduceExpr:
    op: str  # "reduce_sum", "reduce_max", "reduce_min"
    acc_dtype: TypeRef | None
    iter_var: str
    iter_span: Span
    iter_range: RangeExpr
    body_stmts: tuple[Stmt, ...]
    yield_expr: Expr
    span: Span


@dataclass(frozen=True)
class TileZerosExpr:
    """Zero-initialized 2D register/accumulator tile: `tile_zeros<f32>(64, 64)`."""

    dtype: TypeRef
    rows: int
    cols: int
    span: Span


@dataclass(frozen=True)
class SimdgroupZerosExpr:
    """Zero-initialized 8x8 simdgroup matrix: `simdgroup_zeros<f32, 8, 8>()`."""

    dtype: TypeRef
    rows: int
    cols: int
    span: Span


@dataclass(frozen=True)
class SimdgroupLoadExpr:
    """Explicit 8x8 simdgroup_matrix load: `simdgroup_load<T, 8, 8>(src, row, col, ld[, transpose])`."""

    dtype: TypeRef
    rows: int
    cols: int
    src: Expr
    row_off: Expr
    col_off: Expr
    ld: Expr
    transpose: bool
    span: Span


Expr = Union[
    NumberLit,
    BoolLit,
    IdentExpr,
    IndexExpr,
    UnaryExpr,
    BinaryExpr,
    CastExpr,
    CallExpr,
    ReduceExpr,
    TileZerosExpr,
    SimdgroupZerosExpr,
    SimdgroupLoadExpr,
]


@dataclass(frozen=True)
class LetStmt:
    name: str
    name_span: Span
    dtype: TypeRef | None
    value: Expr
    span: Span


@dataclass(frozen=True)
class AssignStmt:
    target: str
    target_span: Span
    indices: tuple[Expr, ...]
    value: Expr
    span: Span


@dataclass(frozen=True)
class IfStmt:
    cond: Expr
    then_body: tuple[Stmt, ...]
    else_body: tuple[Stmt, ...]
    span: Span


@dataclass(frozen=True)
class SharedDecl:
    """Threadgroup shared memory buffer declaration: `shared buf: tensor<f32>[256];` or `shared sa: tensor<T>[64, 32];`."""

    name: str
    name_span: Span
    dtype: TypeRef
    size: int
    span: Span
    dims: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.dims:
            object.__setattr__(self, "dims", (self.size,))


@dataclass(frozen=True)
class BarrierStmt:
    """Threadgroup barrier statement: `barrier();`."""

    scope: str
    span: Span


@dataclass(frozen=True)
class ForStmt:
    """Cooperative loop (`for c in 0..N`) or tiled loop (`for t in tile(0..N, 256)`)."""

    var: str
    var_span: Span
    iter_range: RangeExpr
    tile_size: int | None
    body: tuple[Stmt, ...]
    span: Span


@dataclass(frozen=True)
class TileOpStmt:
    """Cooperative tile intrinsic statement: `tile_load(...)`, `tile_store(...)`, or `tile_dequant_q4(...)`."""

    op: str  # "tile_load" | "tile_store" | "tile_dequant_q4"
    args: tuple[Expr, ...]
    span: Span


@dataclass(frozen=True)
class SimdgroupOpStmt:
    """Simdgroup MMA / blocked GEMM statement: `gemm_tile(...)`, `simdgroup_mma(...)`, `simdgroup_store(...)`."""

    op: str  # "gemm_tile" | "simdgroup_mma" | "simdgroup_store"
    args: tuple[Expr, ...]
    span: Span


@dataclass(frozen=True)
class ParallelStmt:
    vars: tuple[str, ...]
    var_spans: tuple[Span, ...]
    ranges: tuple[RangeExpr, ...]
    body: tuple[Stmt, ...]
    span: Span
    tile_sizes: tuple[int | None, ...] = ()

    def __post_init__(self) -> None:
        if not self.tile_sizes:
            object.__setattr__(self, "tile_sizes", tuple(None for _ in self.vars))


Stmt = Union[
    LetStmt,
    AssignStmt,
    IfStmt,
    ParallelStmt,
    SharedDecl,
    BarrierStmt,
    ForStmt,
    TileOpStmt,
    SimdgroupOpStmt,
]


@dataclass(frozen=True)
class KernelDecl:
    name: str
    name_span: Span
    type_params: tuple[TypeParam, ...]
    params: tuple[Param, ...]
    body: tuple[Stmt, ...]
    span: Span
    attributes: dict[str, str | int] = field(default_factory=dict)
