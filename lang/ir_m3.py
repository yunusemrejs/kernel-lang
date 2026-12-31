"""M3 semantic validation & Contract v0.2 IR lowering for tiles and threadgroup memory."""

from __future__ import annotations

from typing import Any

from lang.ast import BarrierStmt, ForStmt, IdentExpr, NumberLit, SharedDecl, TileOpStmt
from lang.diagnostics import FixHint

APPLE7_MAX_SHARED_BYTES = 32768
APPLE7_RESERVED_SCRATCH_BYTES = 256  # _tg_scratch[32] + _tg_broadcast + alignment
DTYPE_BYTES: dict[str, int] = {
    "f32": 4,
    "f16": 2,
    "bf16": 2,
    "i32": 4,
    "u32": 4,
    "u16": 2,
    "u8": 1,
    "i8": 1,
    "bool": 1,
}
_VALID_BARRIER_SCOPES = frozenset({"mem_threadgroup", "mem_device", "mem_none"})


def check_shared_decl(lowerer: Any, stmt: SharedDecl, env: dict[str, str], *, in_parallel: bool) -> None:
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
    if stmt.size <= 0:
        lowerer.diags.error(
            "KLE0112",
            f"Shared buffer '{stmt.name}' size must be positive, got {stmt.size}.",
            stmt.span,
            [FixHint(summary="Specify a positive constant integer element count, e.g. `[256]`.")],
        )
        return
    nbytes = stmt.size * DTYPE_BYTES[dt]
    new_total = lowerer.shared_memory_bytes + nbytes
    if new_total + APPLE7_RESERVED_SCRATCH_BYTES > APPLE7_MAX_SHARED_BYTES:
        lowerer.diags.error(
            "KLE0112",
            f"Threadgroup shared memory usage ({new_total} bytes + {APPLE7_RESERVED_SCRATCH_BYTES} bytes runtime scratch) "
            f"exceeds Apple7 hardware limit ({APPLE7_MAX_SHARED_BYTES} bytes).",
            stmt.span,
            [FixHint(summary="Reduce tile/shared buffer element count or use a narrower element dtype (e.g. f16/bf16).")],
        )
        return
    lowerer.has_reduction = True  # threadgroup-cooperative execution mode
    lowerer.shared_memory_bytes = new_total
    lowerer.shared_buffers[stmt.name] = (dt, stmt.size, stmt.dtype.name)
    lowerer.body_ops.append(
        {
            "dst": stmt.name,
            "op": "tg_alloc",
            "args": [],
            "attrs": {"dtype": dt, "count": stmt.size, "align": 16},
            "dtype": dt,
        }
    )


def check_barrier_stmt(lowerer: Any, stmt: BarrierStmt, *, in_parallel: bool) -> None:
    if not in_parallel:
        lowerer.diags.error(
            "KLE0112",
            "`barrier()` is only valid inside a `parallel` block.",
            stmt.span,
            [FixHint(summary="Place `barrier()` inside the `parallel` body.")],
        )
        return
    if stmt.scope not in _VALID_BARRIER_SCOPES:
        lowerer.diags.error(
            "KLE0112",
            f"Unknown barrier scope {stmt.scope!r}; expected one of {sorted(_VALID_BARRIER_SCOPES)}.",
            stmt.span,
            [FixHint(summary="Use `barrier()` (default `mem_threadgroup`).")],
        )
        return
    lowerer.has_reduction = True
    lowerer.body_ops.append({"op": "tg_barrier", "args": [], "attrs": {"scope": stmt.scope}})


def check_for_stmt(lowerer: Any, stmt: ForStmt, env: dict[str, str], *, in_parallel: bool) -> None:
    if not in_parallel:
        lowerer.diags.error(
            "KLE0110",
            "`for` loop must appear inside a `parallel` block.",
            stmt.span,
            [FixHint(summary="Move the `for` loop inside the `parallel` body.")],
        )
        return
    lowerer.has_reduction = True
    lowerer._check_expr(stmt.iter_range.start, env, expected="u32")
    lowerer._check_expr(stmt.iter_range.end, env, expected="u32")
    if stmt.tile_size is not None and stmt.tile_size <= 0:
        lowerer.diags.error(
            "KLE0112",
            f"`tile` size must be positive, got {stmt.tile_size}.",
            stmt.span,
            [FixHint(summary="Pass a positive integer tile size, e.g. `tile(0..N, 256)`.")],
        )
        return
    child_env = dict(env)
    if stmt.var in child_env:
        lowerer.diags.error(
            "KLE0101",
            f"Loop variable '{stmt.var}' shadows an existing variable.",
            stmt.var_span,
            [FixHint(summary=f"Choose a fresh loop variable name instead of '{stmt.var}'.")],
        )
    child_env[stmt.var] = "u32"
    lowerer.body_ops.append(
        {
            "op": "for_begin",
            "args": [stmt.var],
            "attrs": {
                "bound": lowerer._range_end_label(stmt.iter_range.end),
                "tile_size": stmt.tile_size,
            },
        }
    )
    for inner in stmt.body:
        lowerer._check_stmt(inner, child_env, in_parallel=True)
    lowerer.body_ops.append({"op": "for_end", "args": [stmt.var], "attrs": {}})


def check_tile_op_stmt(lowerer: Any, stmt: TileOpStmt, env: dict[str, str], *, in_parallel: bool) -> None:
    if not in_parallel:
        lowerer.diags.error(
            "KLE0112",
            f"`{stmt.op}` is only valid inside a `parallel` block.",
            stmt.span,
            [FixHint(summary=f"Place `{stmt.op}(...)` inside the `parallel` body.")],
        )
        return
    lowerer.has_reduction = True

    if stmt.op == "tile_load":
        # tile_load(shared_dst, dev_src, row, col_start, tile_len, bound, pad_val)
        if len(stmt.args) != 7:
            lowerer.diags.error(
                "KLE0108",
                f"`tile_load` expects 7 arguments (shared_dst, dev_src, row, col_start, tile_len, bound, pad_val), got {len(stmt.args)}.",
                stmt.span,
                [FixHint(summary="Call `tile_load(smem, x, r, t, TILE, N, 0.0);`.")],
            )
            return
        dst_e, src_e, row_e, col_e, len_e, bnd_e, pad_e = stmt.args
        if not isinstance(dst_e, IdentExpr) or dst_e.name not in lowerer.shared_buffers:
            lowerer.diags.error(
                "KLE0103",
                "`tile_load` first argument must be a declared `shared` buffer.",
                dst_e.span,
                [FixHint(summary="Declare `shared smem: tensor<f32>[TILE];` before `tile_load`.")],
            )
            return
        if not isinstance(src_e, IdentExpr) or src_e.name not in lowerer.buffers:
            lowerer.diags.error(
                "KLE0103",
                "`tile_load` second argument must be a declared `in`/`inout` tensor parameter.",
                src_e.span,
                [FixHint(summary="Pass an input tensor parameter as the second argument.")],
            )
            return
        dev_buf = lowerer.buffers[src_e.name]
        if dev_buf.access == "write" or len(dev_buf.dims) != 2:
            lowerer.diags.error(
                "KLE0105",
                f"`tile_load` source '{dev_buf.name}' must be a readable 2D tensor.",
                src_e.span,
                [FixHint(summary="Use a 2D `in` or `inout` tensor for `tile_load`.")],
            )
            return
        sh_dt, sh_size, _ = lowerer.shared_buffers[dst_e.name]
        if isinstance(len_e, NumberLit) and not len_e.is_float and int(len_e.value) > sh_size:
            lowerer.diags.error(
                "KLE0112",
                f"`tile_load` tile_len ({int(len_e.value)}) exceeds shared buffer '{dst_e.name}' size ({sh_size}).",
                len_e.span,
                [FixHint(summary=f"Set tile_len <= {sh_size} or enlarge `shared {dst_e.name}`.")],
            )
            return
        r_ssa, _ = lowerer._check_expr(row_e, env, expected="u32")
        c_ssa, _ = lowerer._check_expr(col_e, env, expected="u32")
        l_ssa, _ = lowerer._check_expr(len_e, env, expected="u32")
        b_ssa, _ = lowerer._check_expr(bnd_e, env, expected="u32")
        p_ssa, _ = lowerer._check_expr(pad_e, env, expected=sh_dt)
        lowerer.body_ops.append(
            {
                "dst": dst_e.name,
                "op": "tile_load",
                "args": [src_e.name, r_ssa or "r", c_ssa or "c"],
                "attrs": {
                    "rows": 1,
                    "cols": int(len_e.value) if isinstance(len_e, NumberLit) else sh_size,
                    "stride": b_ssa or "N",
                    "mask_oob": True,
                    "pad_val": pad_e.value if isinstance(pad_e, NumberLit) else (p_ssa or 0.0),
                },
                "dtype": sh_dt,
            }
        )
        return

    if stmt.op == "tile_store":
        # tile_store(dev_dst, shared_src, row, col_start, tile_len, bound)
        if len(stmt.args) != 6:
            lowerer.diags.error(
                "KLE0108",
                f"`tile_store` expects 6 arguments (dev_dst, shared_src, row, col_start, tile_len, bound), got {len(stmt.args)}.",
                stmt.span,
                [FixHint(summary="Call `tile_store(out, smem, r, t, TILE, N);`.")],
            )
            return
        dst_e, src_e, row_e, col_e, len_e, bnd_e = stmt.args
        if not isinstance(dst_e, IdentExpr) or dst_e.name not in lowerer.buffers:
            lowerer.diags.error(
                "KLE0103",
                "`tile_store` first argument must be a declared `out`/`inout` tensor parameter.",
                dst_e.span,
                [FixHint(summary="Pass an output tensor parameter as the first argument.")],
            )
            return
        dev_buf = lowerer.buffers[dst_e.name]
        if dev_buf.access == "read" or len(dev_buf.dims) != 2:
            lowerer.diags.error(
                "KLE0105",
                f"`tile_store` destination '{dev_buf.name}' must be a writable 2D tensor.",
                dst_e.span,
                [FixHint(summary="Use a 2D `out` or `inout` tensor for `tile_store`.")],
            )
            return
        if not isinstance(src_e, IdentExpr) or src_e.name not in lowerer.shared_buffers:
            lowerer.diags.error(
                "KLE0103",
                "`tile_store` second argument must be a declared `shared` buffer.",
                src_e.span,
                [FixHint(summary="Pass a `shared` threadgroup buffer as the second argument.")],
            )
            return
        sh_dt, sh_size, _ = lowerer.shared_buffers[src_e.name]
        if isinstance(len_e, NumberLit) and not len_e.is_float and int(len_e.value) > sh_size:
            lowerer.diags.error(
                "KLE0112",
                f"`tile_store` tile_len ({int(len_e.value)}) exceeds shared buffer '{src_e.name}' size ({sh_size}).",
                len_e.span,
                [FixHint(summary=f"Set tile_len <= {sh_size} or enlarge `shared {src_e.name}`.")],
            )
            return
        r_ssa, _ = lowerer._check_expr(row_e, env, expected="u32")
        c_ssa, _ = lowerer._check_expr(col_e, env, expected="u32")
        lowerer._check_expr(len_e, env, expected="u32")
        b_ssa, _ = lowerer._check_expr(bnd_e, env, expected="u32")
        lowerer.written_outputs.add(dev_buf.name)
        lowerer.body_ops.append(
            {
                "op": "tile_store",
                "args": [dev_buf.name, r_ssa or "r", c_ssa or "c", src_e.name],
                "attrs": {
                    "rows": 1,
                    "cols": int(len_e.value) if isinstance(len_e, NumberLit) else sh_size,
                    "stride": b_ssa or "N",
                    "mask_oob": True,
                },
                "dtype": sh_dt,
            }
        )
