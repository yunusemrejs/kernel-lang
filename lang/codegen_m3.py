"""M3 codegen helpers: TuneConfig, threadgroup shared memory, cooperative/tiled loops, and TG-cached softmax."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from lang.ast import (
    AssignStmt,
    BarrierStmt,
    BinaryExpr,
    CallExpr,
    CastExpr,
    Expr,
    ForStmt,
    IdentExpr,
    LetStmt,
    ParallelStmt,
    ReduceExpr,
    SharedDecl,
    Stmt,
    TileOpStmt,
)


@dataclass(frozen=True)
class TuneConfig:
    """Compile-time / launch-time tuning parameters for Apple7 Metal kernels."""

    tg_size: int | None = None      # Override threadgroup width (32..1024, multiple of 32)
    unroll: int = 4                 # Inner loop unroll factor (1, 2, 4, 8)
    tg_cache_elems: int = 0         # >0 enables on-chip threadgroup SRAM row cache up to this N

    def validate(self) -> None:
        if self.tg_size is not None and (self.tg_size < 32 or self.tg_size > 1024 or self.tg_size % 32 != 0):
            raise ValueError(f"tg_size must be a multiple of 32 in [32, 1024], got {self.tg_size}")
        if self.unroll not in (1, 2, 4, 8):
            raise ValueError(f"unroll must be one of (1, 2, 4, 8), got {self.unroll}")
        if self.tg_cache_elems < 0 or self.tg_cache_elems * 4 > 32768 - 256:
            raise ValueError(
                f"tg_cache_elems={self.tg_cache_elems} exceeds Apple7 32 KB threadgroup SRAM budget"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tg_size": self.tg_size,
            "unroll": self.unroll,
            "tg_cache_elems": self.tg_cache_elems,
        }


DEFAULT_SOFTMAX_TUNE_CONFIG = TuneConfig(tg_size=128, unroll=1, tg_cache_elems=0)


def emit_shared_decl(emitter: Any, stmt: SharedDecl, lines: list[str], indent: str) -> None:
    mt = emitter._metal_type(stmt.dtype.name)
    emitter.shared_types[stmt.name] = mt
    lines.append(f"{indent}threadgroup {mt} {stmt.name}[{stmt.size}];")


def emit_barrier_stmt(stmt: BarrierStmt, lines: list[str], indent: str) -> None:
    lines.append(f"{indent}threadgroup_barrier(metal::mem_flags::{stmt.scope});")


def emit_tile_op_stmt(emitter: Any, stmt: TileOpStmt, lines: list[str], indent: str, env_renames: dict[str, str]) -> None:
    if stmt.op == "tile_load":
        dst_e, src_e, row_e, col_e, len_e, bnd_e, pad_e = stmt.args
        assert isinstance(dst_e, IdentExpr) and isinstance(src_e, IdentExpr)
        sh_mt = emitter.shared_types.get(dst_e.name, "float")
        row_s = emitter._emit_expr(row_e, env_renames)
        col_s = emitter._emit_expr(col_e, env_renames)
        len_s = emitter._emit_expr(len_e, env_renames)
        bnd_s = emitter._emit_expr(bnd_e, env_renames)
        pad_s = emitter._emit_expr(pad_e, env_renames)
        src_shape = emitter.buffers[src_e.name]["shape"]
        stride_s = str(src_shape[1])
        lines.append(f"{indent}for (uint _tk = _tid; _tk < uint({len_s}); _tk += _tpg) {{")
        lines.append(f"{indent}    const uint _tc = uint({col_s}) + _tk;")
        lines.append(
            f"{indent}    {dst_e.name}[_tk] = (_tc < uint({bnd_s})) "
            f"? static_cast<{sh_mt}>({src_e.name}[uint({row_s}) * {stride_s} + _tc]) "
            f": static_cast<{sh_mt}>({pad_s});"
        )
        lines.append(f"{indent}}}")
        return

    if stmt.op == "tile_store":
        dst_e, src_e, row_e, col_e, len_e, bnd_e = stmt.args
        assert isinstance(dst_e, IdentExpr) and isinstance(src_e, IdentExpr)
        dst_mt = emitter._metal_type(emitter.buffers[dst_e.name]["generic_dtype"])
        row_s = emitter._emit_expr(row_e, env_renames)
        col_s = emitter._emit_expr(col_e, env_renames)
        len_s = emitter._emit_expr(len_e, env_renames)
        bnd_s = emitter._emit_expr(bnd_e, env_renames)
        dst_shape = emitter.buffers[dst_e.name]["shape"]
        stride_s = str(dst_shape[1])
        lines.append(f"{indent}for (uint _tk = _tid; _tk < uint({len_s}); _tk += _tpg) {{")
        lines.append(f"{indent}    const uint _tc = uint({col_s}) + _tk;")
        lines.append(f"{indent}    if (_tc < uint({bnd_s})) {{")
        lines.append(
            f"{indent}        {dst_e.name}[uint({row_s}) * {stride_s} + _tc] = static_cast<{dst_mt}>({src_e.name}[_tk]);"
        )
        lines.append(f"{indent}    }}")
        lines.append(f"{indent}}}")


def emit_for_stmt(
    emitter: Any,
    stmt: ForStmt,
    lines: list[str],
    indent: str,
    env_renames: dict[str, str],
    unroll: int,
) -> None:
    start_s = emitter._emit_expr(stmt.iter_range.start, env_renames)
    end_s = emitter._emit_expr(stmt.iter_range.end, env_renames)

    if stmt.tile_size is not None:
        # Tiled loop: every thread steps through tiles in lockstep
        lines.append(
            f"{indent}for (uint {stmt.var} = uint({start_s}); {stmt.var} < uint({end_s}); {stmt.var} += {stmt.tile_size}u) {{"
        )
        for inner in stmt.body:
            emitter._emit_coop_stmt(inner, lines, indent + "    ", env_renames)
        lines.append(f"{indent}}}")
        return

    # Cooperative threadgroup-strided loop across [start, end)
    u = max(1, int(unroll))
    lines.append(f"{indent}{{")
    lines.append(f"{indent}    const uint _f_end = uint({end_s});")
    lines.append(f"{indent}    uint _fc = uint({start_s}) + _tid;")
    if u > 1:
        lines.append(f"{indent}    const uint _f_stride = _tpg * {u}u;")
        lines.append(f"{indent}    for (; _fc + _tpg * {u - 1}u < _f_end; _fc += _f_stride) {{")
        for lane_k in range(u):
            off = "_fc" if lane_k == 0 else f"(_fc + _tpg * {lane_k}u)"
            lines.append(f"{indent}        {{")
            lines.append(f"{indent}            const uint {stmt.var} = {off};")
            for inner in stmt.body:
                emitter._emit_coop_stmt(inner, lines, indent + "            ", env_renames)
            lines.append(f"{indent}        }}")
        lines.append(f"{indent}    }}")
    lines.append(f"{indent}    for (; _fc < _f_end; _fc += _tpg) {{")
    lines.append(f"{indent}        const uint {stmt.var} = _fc;")
    for inner in stmt.body:
        emitter._emit_coop_stmt(inner, lines, indent + "        ", env_renames)
    lines.append(f"{indent}    }}")
    lines.append(f"{indent}}}")


def _detect_row_softmax_pattern(ir: Any, p_stmt: ParallelStmt) -> tuple[str, str, str, str] | None:
    """Detect canonical 2D last-axis softmax pattern for safe TG-SRAM single-DRAM-read fusion.

    Returns (in_buf, out_buf, row_var, inner_dim) or None.
    """
    in_bufs = [b for b in ir.buffers if b["access"] == "read" and b["rank"] == 2]
    out_bufs = [b for b in ir.buffers if b["access"] == "write" and b["rank"] == 2]
    if len(in_bufs) != 1 or len(out_bufs) != 1 or len(p_stmt.vars) != 1:
        return None
    if in_bufs[0]["shape"] != out_bufs[0]["shape"]:
        return None

    in_name = in_bufs[0]["name"]
    out_name = out_bufs[0]["name"]
    row_var = p_stmt.vars[0]
    inner_dim = str(in_bufs[0]["shape"][1])

    # Expect reduce_max, reduce_sum(exp(x - m)), and cooperative for-loop writing out[r, c]
    has_max = False
    has_sum_exp = False
    has_write_for = False
    for st in p_stmt.body:
        if isinstance(st, LetStmt) and isinstance(st.value, ReduceExpr):
            if st.value.op == "reduce_max":
                has_max = True
            elif st.value.op == "reduce_sum" and isinstance(st.value.yield_expr, CallExpr) and st.value.yield_expr.callee == "exp":
                has_sum_exp = True
        elif isinstance(st, ForStmt) and st.tile_size is None:
            for inner in st.body:
                if isinstance(inner, AssignStmt) and inner.target == out_name:
                    has_write_for = True
    if has_max and has_sum_exp and has_write_for:
        return in_name, out_name, row_var, inner_dim
    return None


def emit_tg_cached_softmax_branch(
    emitter: Any,
    p_stmt: ParallelStmt,
    tg_cache_elems: int,
    unroll: int,
) -> list[str] | None:
    """Emit an Apple7 threadgroup-SRAM cached single-DRAM-read softmax fast path when N <= tg_cache_elems."""
    pat = _detect_row_softmax_pattern(emitter.ir, p_stmt)
    if pat is None or tg_cache_elems <= 0:
        return None
    in_name, out_name, row_var, inner_dim = pat
    out_mt = emitter._metal_type(emitter.buffers[out_name]["generic_dtype"])
    u = max(1, int(unroll))

    lines: list[str] = [
        f"threadgroup float _tg_row_cache[{tg_cache_elems}];",
        f"if ({inner_dim} <= {tg_cache_elems}u) {{",
        f"    const uint _row_off = {row_var} * {inner_dim};",
        "    // Pass 1: single DRAM read -> threadgroup SRAM cache + register max reduction",
        "    float _rmax = -INFINITY;",
        "    {",
        "        uint _c = _tid;",
    ]
    if u > 1:
        lines.append(f"        const uint _stride = _tpg * {u}u;")
        lines.append(f"        for (; _c + _tpg * {u - 1}u < {inner_dim}; _c += _stride) {{")
        for k in range(u):
            idx = "_c" if k == 0 else f"(_c + _tpg * {k}u)"
            lines.append(f"            const float _v{k} = static_cast<float>({in_name}[_row_off + {idx}]);")
            lines.append(f"            _tg_row_cache[{idx}] = _v{k};")
            lines.append(f"            _rmax = metal::max(_rmax, _v{k});")
        lines.append("        }")
    lines += [
        f"        for (; _c < {inner_dim}; _c += _tpg) {{",
        f"            const float _v = static_cast<float>({in_name}[_row_off + _c]);",
        "            _tg_row_cache[_c] = _v;",
        "            _rmax = metal::max(_rmax, _v);",
        "        }",
        "    }",
        "    _rmax = metal::simd_max(_rmax);",
        "    if (_num_simds > 1u) {",
        "        if (_simd_lane == 0u) { _tg_scratch[_simd_id] = _rmax; }",
        "        threadgroup_barrier(metal::mem_flags::mem_threadgroup);",
        "        if (_simd_id == 0u) {",
        "            float _sv = (_simd_lane < _num_simds) ? _tg_scratch[_simd_lane] : -INFINITY;",
        "            _sv = metal::simd_max(_sv);",
        "            if (_simd_lane == 0u) { _tg_scratch[0] = _sv; }",
        "        }",
        "        threadgroup_barrier(metal::mem_flags::mem_threadgroup);",
        "        _rmax = _tg_scratch[0];",
        "    }",
        "    // Pass 2: compute exp(x - max) once in SRAM and reduce sum",
        "    float _rsum = 0.0f;",
        "    {",
        "        uint _c = _tid;",
    ]
    if u > 1:
        lines.append(f"        const uint _stride = _tpg * {u}u;")
        lines.append(f"        for (; _c + _tpg * {u - 1}u < {inner_dim}; _c += _stride) {{")
        for k in range(u):
            idx = "_c" if k == 0 else f"(_c + _tpg * {k}u)"
            lines.append(f"            const float _e{k} = metal::exp(_tg_row_cache[{idx}] - _rmax);")
            lines.append(f"            _tg_row_cache[{idx}] = _e{k};")
            lines.append(f"            _rsum += _e{k};")
        lines.append("        }")
    lines += [
        f"        for (; _c < {inner_dim}; _c += _tpg) {{",
        "            const float _e = metal::exp(_tg_row_cache[_c] - _rmax);",
        "            _tg_row_cache[_c] = _e;",
        "            _rsum += _e;",
        "        }",
        "    }",
        "    _rsum = metal::simd_sum(_rsum);",
        "    if (_num_simds > 1u) {",
        "        if (_simd_lane == 0u) { _tg_scratch[_simd_id] = _rsum; }",
        "        threadgroup_barrier(metal::mem_flags::mem_threadgroup);",
        "        if (_simd_id == 0u) {",
        "            float _sv = (_simd_lane < _num_simds) ? _tg_scratch[_simd_lane] : 0.0f;",
        "            _sv = metal::simd_sum(_sv);",
        "            if (_simd_lane == 0u) { _tg_scratch[0] = _sv; }",
        "        }",
        "        threadgroup_barrier(metal::mem_flags::mem_threadgroup);",
        "        _rsum = _tg_scratch[0];",
        "    }",
        "    const float _inv_s = 1.0f / _rsum;",
        "    // Pass 3: normalize from SRAM -> single DRAM write",
        "    {",
        "        uint _c = _tid;",
    ]
    if u > 1:
        lines.append(f"        const uint _stride = _tpg * {u}u;")
        lines.append(f"        for (; _c + _tpg * {u - 1}u < {inner_dim}; _c += _stride) {{")
        for k in range(u):
            idx = "_c" if k == 0 else f"(_c + _tpg * {k}u)"
            lines.append(f"            {out_name}[_row_off + {idx}] = static_cast<{out_mt}>(_tg_row_cache[{idx}] * _inv_s);")
        lines.append("        }")
    lines += [
        f"        for (; _c < {inner_dim}; _c += _tpg) {{",
        f"            {out_name}[_row_off + _c] = static_cast<{out_mt}>(_tg_row_cache[_c] * _inv_s);",
        "        }",
        "    }",
        "    return;",
        "}",
    ]
    return lines
