"""M4 semantic validation & Contract v0.2 IR lowering for 2D blocked tiles and simdgroup_matrix MMA."""

from __future__ import annotations

import math
from typing import Any

from lang.ast import (
    IdentExpr,
    NumberLit,
    SharedDecl,
    SimdgroupLoadExpr,
    SimdgroupOpStmt,
    SimdgroupZerosExpr,
    TileOpStmt,
    TileZerosExpr,
)
from lang.diagnostics import FixHint
from lang.ir_m3 import APPLE7_MAX_SHARED_BYTES, APPLE7_RESERVED_SCRATCH_BYTES, DTYPE_BYTES

_SIMDGROUP_VALID_DTYPES = frozenset({"f32", "f16", "bf16"})
_LOW_PREC_DTYPES = frozenset({"f16", "bf16"})


def check_shared_decl_m4(lowerer: Any, stmt: SharedDecl, env: dict[str, str], *, in_parallel: bool) -> None:
    """Validate 1D/2D/3D threadgroup `shared` declaration and enforce Apple7 32 KB SRAM budget."""
    if not in_parallel:
        lowerer.diags.error(
            "KLE0112",
            "`shared` threadgroup buffer must be declared inside a `parallel` block.",
            stmt.span,
            [FixHint(summary="Move `shared` declaration inside the `parallel` body.")],
        )
        return
    if stmt.name in lowerer.shared_buffers or stmt.name in lowerer.buffers or stmt.name in env:
        lowerer.diags.error(
            "KLE0101",
            f"Shared buffer '{stmt.name}' shadows an existing identifier.",
            stmt.name_span,
            [FixHint(summary=f"Choose a unique shared buffer name instead of '{stmt.name}'.")],
        )
        return
    dt = lowerer._resolve_type(stmt.dtype.name, stmt.dtype.span)
    if dt is None:
        return
    dims = stmt.dims if stmt.dims else (stmt.size,)
    if len(dims) < 1 or len(dims) > 3:
        lowerer.diags.error(
            "KLE0112",
            f"Shared buffer '{stmt.name}' has unsupported rank {len(dims)} (expected 1..3).",
            stmt.span,
            [FixHint(summary="Use 1D `[N]`, 2D `[R, C]`, or 3D double-buffered `[2, R, C]` shared dimensions.")],
        )
        return
    if any(d <= 0 for d in dims):
        lowerer.diags.error(
            "KLE0112",
            f"Shared buffer '{stmt.name}' dimensions must all be positive, got {list(dims)}.",
            stmt.span,
            [FixHint(summary="Specify positive constant integer dimensions, e.g. `[64, 32]`.")],
        )
        return
    if len(dims) == 3 and dims[0] != 2:
        lowerer.diags.error(
            "KLE0112",
            f"3D shared buffer '{stmt.name}' leading double-buffer dimension must be 2, got {dims[0]}.",
            stmt.span,
            [FixHint(summary="Use `[2, R, C]` for double-buffered threadgroup tiles.")],
        )
        return

    total_elems = math.prod(dims)
    nbytes = total_elems * DTYPE_BYTES[dt]
    new_total = lowerer.shared_memory_bytes + nbytes
    # For 1D M3 reduction/cooperative buffers, preserve 256B reserved scratch for _tg_scratch/_tg_broadcast.
    # For 2D/3D tiled GEMM buffers (no reduction scratch), enforce strict 32,768B Apple7 hardware cap.
    reserved = APPLE7_RESERVED_SCRATCH_BYTES if len(dims) == 1 else 0
    if new_total + reserved > APPLE7_MAX_SHARED_BYTES:
        extra = f" + {reserved} bytes runtime scratch" if reserved else ""
        lowerer.diags.error(
            "KLE0112",
            f"Threadgroup shared memory usage ({new_total} bytes{extra}) "
            f"exceeds Apple7 hardware limit ({APPLE7_MAX_SHARED_BYTES} bytes).",
            stmt.span,
            [FixHint(summary="Reduce tile/shared buffer dimensions, disable double buffering, or use f16/bf16 storage.")],
        )
        return

    if len(dims) == 1:
        lowerer.has_reduction = True
    else:
        lowerer.has_tiled_2d = True
    lowerer.shared_memory_bytes = new_total
    lowerer.shared_buffers[stmt.name] = (dt, total_elems, stmt.dtype.name)
    lowerer.shared_dims[stmt.name] = dims
    attrs: dict[str, Any] = {"dtype": dt, "count": total_elems, "align": 16}
    if len(dims) > 1:
        attrs["shape"] = list(dims)
        attrs["double_buffered"] = len(dims) == 3
    lowerer.body_ops.append(
        {
            "dst": stmt.name,
            "op": "tg_alloc",
            "args": [],
            "attrs": attrs,
            "dtype": dt,
        }
    )


def check_tile_zeros_expr(lowerer: Any, expr: TileZerosExpr) -> tuple[str | None, str | None]:
    """Validate `tile_zeros<f32>(BM, BN)` and emit Contract v0.2 `tile_zeros` op."""
    dt = lowerer._resolve_type(expr.dtype.name, expr.dtype.span)
    if dt is None:
        return None, None
    if dt in _LOW_PREC_DTYPES:
        lowerer.diags.error(
            "KLE0109",
            f"Contract v0.2 forbids low-precision accumulator '{dt}' in `tile_zeros`; GEMM tiles must accumulate in f32.",
            expr.dtype.span,
            [FixHint(summary="Use `tile_zeros<f32>(BM, BN)` for FP32 accumulation.", replacement="f32", span=expr.dtype.span)],
        )
        return None, None
    if expr.rows <= 0 or expr.cols <= 0 or expr.rows % 8 != 0 or expr.cols % 8 != 0:
        lowerer.diags.error(
            "KLE0114",
            f"`tile_zeros` dimensions ({expr.rows}, {expr.cols}) must be positive multiples of 8 for Apple7 simdgroup 8x8 MMA.",
            expr.span,
            [FixHint(summary="Use positive multiples of 8, e.g. `tile_zeros<f32>(64, 64)`.")],
        )
        return None, None
    dst = lowerer._fresh_ssa()
    lowerer.body_ops.append(
        {
            "dst": dst,
            "op": "tile_zeros",
            "args": [],
            "attrs": {"rows": expr.rows, "cols": expr.cols, "dtype": dt},
            "dtype": dt,
        }
    )
    return dst, f"tile_acc<{dt},{expr.rows},{expr.cols}>"


def check_simdgroup_zeros_expr(lowerer: Any, expr: SimdgroupZerosExpr) -> tuple[str | None, str | None]:
    """Validate `simdgroup_zeros<f32, 8, 8>()` and emit Contract v0.2 `tile_zeros` op."""
    dt = lowerer._resolve_type(expr.dtype.name, expr.dtype.span)
    if dt is None:
        return None, None
    if dt not in _SIMDGROUP_VALID_DTYPES:
        lowerer.diags.error(
            "KLE0114",
            f"`simdgroup_zeros` dtype '{dt}' is unsupported; expected f32, f16, or bf16.",
            expr.dtype.span,
            [FixHint(summary="Use `simdgroup_zeros<f32, 8, 8>()` for FP32 MMA accumulation.")],
        )
        return None, None
    if expr.rows != 8 or expr.cols != 8:
        lowerer.diags.error(
            "KLE0114",
            f"Apple7 Metal simdgroup_matrix requires 8x8 shape, got {expr.rows}x{expr.cols}.",
            expr.span,
            [FixHint(summary="Use `<f32, 8, 8>` for Apple7 simdgroup_matrix.")],
        )
        return None, None
    lowerer.has_simdgroup_mma = True
    dst = lowerer._fresh_ssa()
    lowerer.body_ops.append(
        {
            "dst": dst,
            "op": "tile_zeros",
            "args": [],
            "attrs": {"rows": 8, "cols": 8, "dtype": dt},
            "dtype": dt,
        }
    )
    return dst, f"sg_mat<{dt},8,8>"


def check_simdgroup_load_expr(
    lowerer: Any,
    expr: SimdgroupLoadExpr,
    env: dict[str, str],
) -> tuple[str | None, str | None]:
    """Validate `simdgroup_load<T, 8, 8>(src, row, col, ld[, transpose])` and emit `simdgroup_load` IR op."""
    dt = lowerer._resolve_type(expr.dtype.name, expr.dtype.span)
    if dt is None:
        return None, None
    if dt not in _SIMDGROUP_VALID_DTYPES:
        lowerer.diags.error(
            "KLE0114",
            f"`simdgroup_load` dtype '{dt}' is unsupported; expected f32, f16, or bf16.",
            expr.dtype.span,
            [FixHint(summary="Use f32, f16, bf16, or generic float parameter `T`.")],
        )
        return None, None
    if expr.rows != 8 or expr.cols != 8:
        lowerer.diags.error(
            "KLE0114",
            f"Apple7 Metal `simdgroup_load` requires 8x8 shape, got {expr.rows}x{expr.cols}.",
            expr.span,
            [FixHint(summary="Use `simdgroup_load<T, 8, 8>(...)`.")],
        )
        return None, None
    if not isinstance(expr.src, IdentExpr) or (
        expr.src.name not in lowerer.shared_buffers and expr.src.name not in lowerer.buffers
    ):
        lowerer.diags.error(
            "KLE0103",
            "`simdgroup_load` source must be a declared `shared` or `in`/`inout` tensor buffer.",
            expr.src.span,
            [FixHint(summary="Pass a `shared` tile or `in` tensor parameter to `simdgroup_load`.")],
        )
        return None, None
    if expr.src.name in lowerer.buffers and lowerer.buffers[expr.src.name].access == "write":
        lowerer.diags.error(
            "KLE0105",
            f"Cannot `simdgroup_load` from write-only `out` buffer '{expr.src.name}'.",
            expr.src.span,
            [FixHint(summary="Load from a `shared` buffer or readable `in`/`inout` tensor.")],
        )
        return None, None

    r_ssa, _ = lowerer._check_expr(expr.row_off, env, expected="u32")
    c_ssa, _ = lowerer._check_expr(expr.col_off, env, expected="u32")
    ld_ssa, _ = lowerer._check_expr(expr.ld, env, expected="u32")
    lowerer.has_simdgroup_mma = True
    dst = lowerer._fresh_ssa()
    lowerer.body_ops.append(
        {
            "dst": dst,
            "op": "simdgroup_load",
            "args": [expr.src.name, ld_ssa or "8"],
            "attrs": {
                "rows": 8,
                "cols": 8,
                "transpose": expr.transpose,
                "dtype": dt,
                "row_off": r_ssa or "0",
                "col_off": c_ssa or "0",
            },
            "dtype": dt,
        }
    )
    return dst, f"sg_mat<{dt},8,8>"


def _parse_tile_acc_type(ty: str) -> tuple[str, int, int] | None:
    if not (ty.startswith("tile_acc<") and ty.endswith(">")):
        return None
    parts = ty[len("tile_acc<") : -1].split(",")
    if len(parts) != 3:
        return None
    return parts[0], int(parts[1]), int(parts[2])


def _parse_sg_mat_type(ty: str) -> tuple[str, int, int] | None:
    if not (ty.startswith("sg_mat<") and ty.endswith(">")):
        return None
    parts = ty[len("sg_mat<") : -1].split(",")
    if len(parts) != 3:
        return None
    return parts[0], int(parts[1]), int(parts[2])


def check_tile_op_2d(lowerer: Any, stmt: TileOpStmt, env: dict[str, str]) -> bool:
    """Handle M4 2D `tile_load` (9 args) and 2D `tile_store` (8 args). Returns True if handled."""
    if stmt.op == "tile_load" and len(stmt.args) == 9:
        # tile_load(shared_dst, dev_src, row_start, col_start, rows, cols, bound_r, bound_c, pad_val)
        dst_e, src_e, r_e, c_e, rows_e, cols_e, br_e, bc_e, pad_e = stmt.args
        if not isinstance(dst_e, IdentExpr) or dst_e.name not in lowerer.shared_buffers:
            lowerer.diags.error(
                "KLE0103",
                "2D `tile_load` first argument must be a declared 2D/3D `shared` buffer.",
                dst_e.span,
                [FixHint(summary="Declare `shared sa: tensor<T>[64, 32];` before 2D `tile_load`.")],
            )
            return True
        sh_dims = lowerer.shared_dims.get(dst_e.name, ())
        if len(sh_dims) not in (2, 3):
            lowerer.diags.error(
                "KLE0104",
                f"2D `tile_load` target '{dst_e.name}' must be a 2D (or 3D double-buffered) `shared` buffer, got shape {list(sh_dims)}.",
                dst_e.span,
                [FixHint(summary=f"Declare `shared {dst_e.name}: tensor<T>[BM, BK];`.")],
            )
            return True
        tile_r, tile_c = (sh_dims[-2], sh_dims[-1])
        if not isinstance(src_e, IdentExpr) or src_e.name not in lowerer.buffers:
            lowerer.diags.error(
                "KLE0103",
                "2D `tile_load` second argument must be a declared `in`/`inout` 2D tensor parameter.",
                src_e.span,
                [FixHint(summary="Pass an input 2D tensor parameter as the second argument.")],
            )
            return True
        dev_buf = lowerer.buffers[src_e.name]
        if dev_buf.access == "write" or len(dev_buf.dims) != 2:
            lowerer.diags.error(
                "KLE0105",
                f"2D `tile_load` source '{dev_buf.name}' must be a readable 2D tensor.",
                src_e.span,
                [FixHint(summary="Use a 2D `in` or `inout` tensor for 2D `tile_load`.")],
            )
            return True
        sh_dt, _, _ = lowerer.shared_buffers[dst_e.name]
        if isinstance(rows_e, NumberLit) and not rows_e.is_float and int(rows_e.value) > tile_r:
            lowerer.diags.error(
                "KLE0112",
                f"2D `tile_load` rows ({int(rows_e.value)}) exceeds shared buffer '{dst_e.name}' rows ({tile_r}).",
                rows_e.span,
                [FixHint(summary=f"Set rows <= {tile_r} or enlarge `shared {dst_e.name}`.")],
            )
            return True
        if isinstance(cols_e, NumberLit) and not cols_e.is_float and int(cols_e.value) > tile_c:
            lowerer.diags.error(
                "KLE0112",
                f"2D `tile_load` cols ({int(cols_e.value)}) exceeds shared buffer '{dst_e.name}' cols ({tile_c}).",
                cols_e.span,
                [FixHint(summary=f"Set cols <= {tile_c} or enlarge `shared {dst_e.name}`.")],
            )
            return True
        r_ssa, _ = lowerer._check_expr(r_e, env, expected="u32")
        c_ssa, _ = lowerer._check_expr(c_e, env, expected="u32")
        lowerer._check_expr(rows_e, env, expected="u32")
        lowerer._check_expr(cols_e, env, expected="u32")
        lowerer._check_expr(br_e, env, expected="u32")
        bc_ssa, _ = lowerer._check_expr(bc_e, env, expected="u32")
        p_ssa, _ = lowerer._check_expr(pad_e, env, expected=sh_dt)
        lowerer.has_tiled_2d = True
        lowerer.body_ops.append(
            {
                "dst": dst_e.name,
                "op": "tile_load",
                "args": [src_e.name, r_ssa or "bm", c_ssa or "kt"],
                "attrs": {
                    "rows": int(rows_e.value) if isinstance(rows_e, NumberLit) else tile_r,
                    "cols": int(cols_e.value) if isinstance(cols_e, NumberLit) else tile_c,
                    "stride": bc_ssa or "K",
                    "mask_oob": True,
                    "pad_val": pad_e.value if isinstance(pad_e, NumberLit) else (p_ssa or 0.0),
                },
                "dtype": sh_dt,
            }
        )
        return True

    if stmt.op == "tile_store" and len(stmt.args) == 8:
        # tile_store(dev_dst, src_acc_or_shared, row_start, col_start, rows, cols, bound_r, bound_c)
        dst_e, src_e, r_e, c_e, rows_e, cols_e, br_e, bc_e = stmt.args
        if not isinstance(dst_e, IdentExpr) or dst_e.name not in lowerer.buffers:
            lowerer.diags.error(
                "KLE0103",
                "2D `tile_store` first argument must be a declared `out`/`inout` 2D tensor parameter.",
                dst_e.span,
                [FixHint(summary="Pass an output 2D tensor parameter as the first argument.")],
            )
            return True
        dev_buf = lowerer.buffers[dst_e.name]
        if dev_buf.access == "read" or len(dev_buf.dims) != 2:
            lowerer.diags.error(
                "KLE0105",
                f"2D `tile_store` destination '{dev_buf.name}' must be a writable 2D tensor.",
                dst_e.span,
                [FixHint(summary="Use a 2D `out` or `inout` tensor for 2D `tile_store`.")],
            )
            return True
        if not isinstance(src_e, IdentExpr):
            lowerer.diags.error(
                "KLE0103",
                "2D `tile_store` second argument must be a 2D `shared` buffer or `tile_zeros` accumulator variable.",
                src_e.span,
                [FixHint(summary="Pass the accumulator tile `acc` or a 2D `shared` buffer.")],
            )
            return True
        is_acc = src_e.name in env and _parse_tile_acc_type(env[src_e.name]) is not None
        is_sh = src_e.name in lowerer.shared_buffers and len(lowerer.shared_dims.get(src_e.name, ())) in (2, 3)
        if not (is_acc or is_sh):
            lowerer.diags.error(
                "KLE0103",
                f"2D `tile_store` source '{src_e.name}' must be a `tile_zeros` accumulator or 2D `shared` buffer.",
                src_e.span,
                [FixHint(summary="Initialize `let acc = tile_zeros<f32>(BM, BN);` and pass `acc` to `tile_store`.")],
            )
            return True
        if is_acc:
            acc_dt, tile_r, tile_c = _parse_tile_acc_type(env[src_e.name])  # type: ignore[misc]
        else:
            acc_dt = lowerer.shared_buffers[src_e.name][0]
            tile_r, tile_c = lowerer.shared_dims[src_e.name][-2:]
        if isinstance(rows_e, NumberLit) and not rows_e.is_float and int(rows_e.value) > tile_r:
            lowerer.diags.error(
                "KLE0112",
                f"2D `tile_store` rows ({int(rows_e.value)}) exceeds source tile '{src_e.name}' rows ({tile_r}).",
                rows_e.span,
                [FixHint(summary=f"Set rows <= {tile_r}.")],
            )
            return True
        if isinstance(cols_e, NumberLit) and not cols_e.is_float and int(cols_e.value) > tile_c:
            lowerer.diags.error(
                "KLE0112",
                f"2D `tile_store` cols ({int(cols_e.value)}) exceeds source tile '{src_e.name}' cols ({tile_c}).",
                cols_e.span,
                [FixHint(summary=f"Set cols <= {tile_c}.")],
            )
            return True
        r_ssa, _ = lowerer._check_expr(r_e, env, expected="u32")
        c_ssa, _ = lowerer._check_expr(c_e, env, expected="u32")
        lowerer._check_expr(rows_e, env, expected="u32")
        lowerer._check_expr(cols_e, env, expected="u32")
        lowerer._check_expr(br_e, env, expected="u32")
        bc_ssa, _ = lowerer._check_expr(bc_e, env, expected="u32")
        lowerer.written_outputs.add(dev_buf.name)
        lowerer.has_tiled_2d = True
        if is_acc:
            lowerer.body_ops.append(
                {
                    "op": "simdgroup_store",
                    "args": [src_e.name, dev_buf.name, bc_ssa or "N"],
                    "attrs": {"rows": 8, "cols": 8, "transpose": False, "dtype": acc_dt},
                    "dtype": acc_dt,
                }
            )
        lowerer.body_ops.append(
            {
                "op": "tile_store",
                "args": [dev_buf.name, r_ssa or "bm", c_ssa or "bn", src_e.name],
                "attrs": {
                    "rows": int(rows_e.value) if isinstance(rows_e, NumberLit) else tile_r,
                    "cols": int(cols_e.value) if isinstance(cols_e, NumberLit) else tile_c,
                    "stride": bc_ssa or "N",
                    "mask_oob": True,
                },
                "dtype": acc_dt,
            }
        )
        return True

    return False


def check_simdgroup_op_stmt(
    lowerer: Any,
    stmt: SimdgroupOpStmt,
    env: dict[str, str],
    *,
    in_parallel: bool,
) -> None:
    """Validate `gemm_tile`, `simdgroup_mma`, and `simdgroup_store` statements and emit Contract v0.2 IR."""
    if not in_parallel:
        lowerer.diags.error(
            "KLE0114",
            f"`{stmt.op}` is only valid inside a `parallel` block.",
            stmt.span,
            [FixHint(summary=f"Move `{stmt.op}(...)` inside the `parallel` body.")],
        )
        return

    if stmt.op == "gemm_tile":
        if len(stmt.args) != 3:
            lowerer.diags.error(
                "KLE0108",
                f"`gemm_tile` expects 3 arguments (a_tile, b_tile, acc_tile), got {len(stmt.args)}.",
                stmt.span,
                [FixHint(summary="Call `gemm_tile(sa, sb, acc);`.")],
            )
            return
        a_e, b_e, c_e = stmt.args
        for label, arg in (("A", a_e), ("B", b_e)):
            if not isinstance(arg, IdentExpr) or arg.name not in lowerer.shared_buffers:
                lowerer.diags.error(
                    "KLE0103",
                    f"`gemm_tile` {label} tile must be a declared 2D/3D `shared` buffer.",
                    arg.span,
                    [FixHint(summary=f"Declare a 2D `shared` tile buffer for {label}.")],
                )
                return
            if len(lowerer.shared_dims.get(arg.name, ())) not in (2, 3):
                lowerer.diags.error(
                    "KLE0114",
                    f"`gemm_tile` {label} tile '{arg.name}' must be 2D `[R, C]` or 3D `[2, R, C]`.",
                    arg.span,
                    [FixHint(summary=f"Declare `shared {arg.name}: tensor<T>[BM, BK];`.")],
                )
                return
        if not isinstance(c_e, IdentExpr) or c_e.name not in env or _parse_tile_acc_type(env[c_e.name]) is None:
            lowerer.diags.error(
                "KLE0103",
                "`gemm_tile` accumulator must be a `tile_zeros<f32>(BM, BN)` variable.",
                c_e.span,
                [FixHint(summary="Declare `let acc = tile_zeros<f32>(BM, BN);` before the K loop.")],
            )
            return
        assert isinstance(a_e, IdentExpr) and isinstance(b_e, IdentExpr) and isinstance(c_e, IdentExpr)
        bm_a, bk_a = lowerer.shared_dims[a_e.name][-2:]
        bk_b, bn_b = lowerer.shared_dims[b_e.name][-2:]
        acc_dt, bm_c, bn_c = _parse_tile_acc_type(env[c_e.name])  # type: ignore[misc]
        a_dt = lowerer.shared_buffers[a_e.name][0]
        b_dt = lowerer.shared_buffers[b_e.name][0]
        if a_dt not in _SIMDGROUP_VALID_DTYPES or b_dt not in _SIMDGROUP_VALID_DTYPES:
            lowerer.diags.error(
                "KLE0114",
                f"`gemm_tile` operands must have float dtypes (f32/f16/bf16), got '{a_dt}' and '{b_dt}'.",
                stmt.span,
                [FixHint(summary="Use f16, bf16, or f32 for `gemm_tile` shared operand buffers.")],
            )
            return
        if acc_dt != "f32":
            lowerer.diags.error(
                "KLE0109",
                f"Contract v0.2 requires f32 accumulator for `gemm_tile`, got '{acc_dt}'.",
                c_e.span,
                [FixHint(summary="Declare `let acc = tile_zeros<f32>(BM, BN);`.")],
            )
            return
        if bk_a != bk_b or bm_a != bm_c or bn_b != bn_c:
            lowerer.diags.error(
                "KLE0114",
                f"`gemm_tile` shape mismatch: A={bm_a}x{bk_a}, B={bk_b}x{bn_b}, acc={bm_c}x{bn_c}.",
                stmt.span,
                [FixHint(summary="Ensure A is [BM, BK], B is [BK, BN], and acc is (BM, BN).")],
            )
            return
        if any(d % 8 != 0 for d in (bm_a, bn_b, bk_a)):
            lowerer.diags.error(
                "KLE0114",
                f"`gemm_tile` dimensions ({bm_a}, {bn_b}, {bk_a}) must all be multiples of 8.",
                stmt.span,
                [FixHint(summary="Use multiples of 8 for BM, BN, and BK (e.g. 64, 64, 32).")],
            )
            return

        lowerer.has_gemm = True
        lowerer.gemm_tile_dims = (bm_a, bn_b, bk_a)
        lowerer.gemm_double_buffered = (
            len(lowerer.shared_dims[a_e.name]) == 3 or len(lowerer.shared_dims[b_e.name]) == 3
        )
        fa_ssa = lowerer._fresh_ssa()
        fb_ssa = lowerer._fresh_ssa()
        lowerer.body_ops.append(
            {
                "dst": fa_ssa,
                "op": "simdgroup_load",
                "args": [a_e.name, str(bk_a)],
                "attrs": {"rows": 8, "cols": 8, "transpose": False, "dtype": a_dt},
                "dtype": a_dt,
            }
        )
        lowerer.body_ops.append(
            {
                "dst": fb_ssa,
                "op": "simdgroup_load",
                "args": [b_e.name, str(bn_b)],
                "attrs": {"rows": 8, "cols": 8, "transpose": False, "dtype": b_dt},
                "dtype": b_dt,
            }
        )
        lowerer.body_ops.append(
            {
                "dst": c_e.name,
                "op": "simdgroup_mma",
                "args": [fa_ssa, fb_ssa, c_e.name],
                "attrs": {"m": 8, "n": 8, "k": 8, "acc_dtype": acc_dt},
                "dtype": acc_dt,
            }
        )
        lowerer.body_ops.append(
            {
                "dst": c_e.name,
                "op": "gemm_tile",
                "args": [a_e.name, b_e.name, c_e.name],
                "attrs": {"bm": bm_a, "bn": bn_b, "bk": bk_a, "acc_dtype": acc_dt},
                "dtype": acc_dt,
            }
        )
        return

    if stmt.op == "simdgroup_mma":
        # Accepts either 3 args `simdgroup_mma(acc, a, b)` or 4 args `simdgroup_multiply_accumulate(d, a, b, c)`
        if len(stmt.args) == 3:
            d_e, a_e, b_e = stmt.args
            c_e = d_e
        elif len(stmt.args) == 4:
            d_e, a_e, b_e, c_e = stmt.args
        else:
            lowerer.diags.error(
                "KLE0108",
                f"`simdgroup_mma` expects 3 arguments (acc, a, b) or 4 arguments (d, a, b, c), got {len(stmt.args)}.",
                stmt.span,
                [FixHint(summary="Call `simdgroup_mma(acc, fa, fb);` or `simdgroup_multiply_accumulate(acc, fa, fb, acc);`.")],
            )
            return
        for label, arg in (("dst", d_e), ("a", a_e), ("b", b_e), ("c", c_e)):
            if not isinstance(arg, IdentExpr) or arg.name not in env or _parse_sg_mat_type(env[arg.name]) is None:
                lowerer.diags.error(
                    "KLE0103",
                    f"`simdgroup_mma` argument '{label}' must be an 8x8 simdgroup_matrix variable.",
                    arg.span,
                    [FixHint(summary="Create operands with `simdgroup_load<T, 8, 8>(...)` and accumulator with `simdgroup_zeros<f32, 8, 8>()`.")],
                )
                return
        assert isinstance(d_e, IdentExpr) and isinstance(a_e, IdentExpr) and isinstance(b_e, IdentExpr) and isinstance(c_e, IdentExpr)
        d_dt, _, _ = _parse_sg_mat_type(env[d_e.name])  # type: ignore[misc]
        a_dt, _, _ = _parse_sg_mat_type(env[a_e.name])  # type: ignore[misc]
        b_dt, _, _ = _parse_sg_mat_type(env[b_e.name])  # type: ignore[misc]
        c_dt, _, _ = _parse_sg_mat_type(env[c_e.name])  # type: ignore[misc]
        if a_dt != b_dt:
            lowerer.diags.error(
                "KLE0106",
                f"`simdgroup_mma` A and B matrix dtypes must match, got '{a_dt}' and '{b_dt}'.",
                stmt.span,
                [FixHint(summary="Load both A and B tiles with the same element dtype.")],
            )
            return
        if d_dt in _LOW_PREC_DTYPES or c_dt in _LOW_PREC_DTYPES:
            lowerer.diags.error(
                "KLE0109",
                f"Contract v0.2 forbids low-precision accumulator ('{d_dt}') in `simdgroup_mma`; accumulate in f32.",
                d_e.span,
                [FixHint(summary="Use `simdgroup_zeros<f32, 8, 8>()` for the accumulator.")],
            )
            return
        lowerer.has_simdgroup_mma = True
        lowerer.body_ops.append(
            {
                "dst": d_e.name,
                "op": "simdgroup_mma",
                "args": [a_e.name, b_e.name, c_e.name],
                "attrs": {"m": 8, "n": 8, "k": 8, "acc_dtype": d_dt},
                "dtype": d_dt,
            }
        )
        return

    if stmt.op == "simdgroup_store":
        # simdgroup_store(mat, dst_buf, row_off, col_off, ld[, transpose])
        if len(stmt.args) not in (5, 6):
            lowerer.diags.error(
                "KLE0108",
                f"`simdgroup_store` expects 5 or 6 arguments (mat, dst, row, col, ld[, transpose]), got {len(stmt.args)}.",
                stmt.span,
                [FixHint(summary="Call `simdgroup_store(acc, out, r, c, N);`.")],
            )
            return
        mat_e, dst_e, r_e, c_e, ld_e = stmt.args[:5]
        if not isinstance(mat_e, IdentExpr) or mat_e.name not in env or _parse_sg_mat_type(env[mat_e.name]) is None:
            lowerer.diags.error(
                "KLE0103",
                "`simdgroup_store` first argument must be an 8x8 simdgroup_matrix variable.",
                mat_e.span,
                [FixHint(summary="Pass an 8x8 simdgroup matrix produced by `simdgroup_zeros` or `simdgroup_load`.")],
            )
            return
        if not isinstance(dst_e, IdentExpr) or (
            dst_e.name not in lowerer.shared_buffers and dst_e.name not in lowerer.buffers
        ):
            lowerer.diags.error(
                "KLE0103",
                "`simdgroup_store` destination must be a declared `shared` or `out`/`inout` tensor buffer.",
                dst_e.span,
                [FixHint(summary="Pass a writable `out`/`inout` tensor or `shared` buffer.")],
            )
            return
        if dst_e.name in lowerer.buffers:
            if lowerer.buffers[dst_e.name].access == "read":
                lowerer.diags.error(
                    "KLE0105",
                    f"Cannot `simdgroup_store` into read-only `in` buffer '{dst_e.name}'.",
                    dst_e.span,
                    [FixHint(summary="Store into a writable `out`/`inout` tensor or `shared` buffer.")],
                )
                return
            lowerer.written_outputs.add(dst_e.name)
        mat_dt, _, _ = _parse_sg_mat_type(env[mat_e.name])  # type: ignore[misc]
        r_ssa, _ = lowerer._check_expr(r_e, env, expected="u32")
        c_ssa, _ = lowerer._check_expr(c_e, env, expected="u32")
        ld_ssa, _ = lowerer._check_expr(ld_e, env, expected="u32")
        lowerer.has_simdgroup_mma = True
        lowerer.body_ops.append(
            {
                "op": "simdgroup_store",
                "args": [mat_e.name, dst_e.name, ld_ssa or "8"],
                "attrs": {
                    "rows": 8,
                    "cols": 8,
                    "transpose": False,
                    "dtype": mat_dt,
                    "row_off": r_ssa or "0",
                    "col_off": c_ssa or "0",
                },
                "dtype": mat_dt,
            }
        )
