"""M5 semantic validation & Contract v0.2 IR lowering for bit ops, nibble unpack, and 4-bit affine QMM."""

from __future__ import annotations

from typing import Any

from lang.ast import CallExpr, IdentExpr, NumberLit, TileOpStmt
from lang.diagnostics import FixHint

_VALID_UNPACK_BITS = frozenset({2, 3, 4, 8})
_VALID_GROUP_SIZES = frozenset({32, 64, 128})
_FLOAT_DTYPES = frozenset({"f32", "f16", "bf16"})
_INT_DTYPES = frozenset({"i32", "u32", "u16", "u8", "i8"})


def check_m5_builtin(
    lowerer: Any,
    expr: CallExpr,
    env: dict[str, str],
    expected: str | None = None,
) -> tuple[str | None, str | None] | None:
    """Validate M5 bit/nibble/dequant builtins (`unpack_u4`, `unpack_bits`, `dequant_affine`, `popcount`).

    Returns `(ssa, dtype)` if `expr.callee` is an M5 builtin, or `None` if not recognized here.
    """
    callee = expr.callee
    if callee == "unpack_u4":
        if len(expr.args) != 2:
            lowerer.diags.error(
                "KLE0108",
                f"`unpack_u4` expects 2 arguments (word, lane), got {len(expr.args)}.",
                expr.span,
                [FixHint(summary="Call `unpack_u4(word, lane)` with a u32 packed word and nibble lane 0..7.")],
            )
            return None, None
        w_ssa, w_dt = lowerer._check_expr(expr.args[0], env, expected="u32")
        l_ssa, l_dt = lowerer._check_expr(expr.args[1], env, expected="u32")
        if w_dt is None or l_dt is None:
            return None, None
        if w_dt not in _INT_DTYPES:
            lowerer.diags.error(
                "KLE0106",
                f"`unpack_u4` word argument must be an integer type (e.g. u32), got '{w_dt}'.",
                expr.args[0].span,
                [FixHint(summary="Pass a `u32` packed weight word to `unpack_u4(word, lane)`.")],
            )
            return None, None
        if l_dt not in _INT_DTYPES:
            lowerer.diags.error(
                "KLE0106",
                f"`unpack_u4` lane argument must be an integer type, got '{l_dt}'.",
                expr.args[1].span,
                [FixHint(summary="Pass an integer lane index (0..7) to `unpack_u4(word, lane)`.")],
            )
            return None, None
        dst = lowerer._fresh_ssa()
        lowerer.body_ops.append(
            {
                "dst": dst,
                "op": "unpack_bits",
                "args": [w_ssa, l_ssa],
                "attrs": {"bits": 4, "signed": False},
                "dtype": "u32",
            }
        )
        return dst, "u32"

    if callee == "unpack_bits":
        if len(expr.args) != 3:
            lowerer.diags.error(
                "KLE0108",
                f"`unpack_bits` expects 3 arguments (word, lane, bits), got {len(expr.args)}.",
                expr.span,
                [FixHint(summary="Call `unpack_bits(word, lane, 4)` with bits in {2, 3, 4, 8}.")],
            )
            return None, None
        w_ssa, w_dt = lowerer._check_expr(expr.args[0], env, expected="u32")
        l_ssa, l_dt = lowerer._check_expr(expr.args[1], env, expected="u32")
        b_arg = expr.args[2]
        if not isinstance(b_arg, NumberLit) or b_arg.is_float or int(b_arg.value) not in _VALID_UNPACK_BITS:
            lowerer.diags.error(
                "KLE0106",
                "`unpack_bits` 3rd argument `bits` must be a compile-time integer in {2, 3, 4, 8}.",
                b_arg.span,
                [FixHint(summary="Pass 2, 3, 4, or 8 as the bit width.")],
            )
            return None, None
        bits = int(b_arg.value)
        if w_dt is None or l_dt is None:
            return None, None
        if w_dt not in _INT_DTYPES or l_dt not in _INT_DTYPES:
            lowerer.diags.error(
                "KLE0106",
                f"`unpack_bits` requires integer word and lane operands, got '{w_dt}' and '{l_dt}'.",
                expr.span,
                [FixHint(summary="Use `u32` (or other integer) operands for `unpack_bits`.")],
            )
            return None, None
        dst = lowerer._fresh_ssa()
        lowerer.body_ops.append(
            {
                "dst": dst,
                "op": "unpack_bits",
                "args": [w_ssa, l_ssa],
                "attrs": {"bits": bits, "signed": False},
                "dtype": "u32",
            }
        )
        return dst, "u32"

    if callee == "dequant_affine":
        if len(expr.args) != 3:
            lowerer.diags.error(
                "KLE0108",
                f"`dequant_affine` expects 3 arguments (q_val, scale, bias), got {len(expr.args)}.",
                expr.span,
                [FixHint(summary="Call `dequant_affine(q, scale, bias)` returning f32.")],
            )
            return None, None
        q_ssa, q_dt = lowerer._check_expr(expr.args[0], env, expected="u32")
        s_ssa, s_dt = lowerer._check_expr(expr.args[1], env, expected="f32")
        b_ssa, b_dt = lowerer._check_expr(expr.args[2], env, expected=s_dt or "f32")
        if q_dt is None or s_dt is None or b_dt is None:
            return None, None
        if q_dt not in (_INT_DTYPES | _FLOAT_DTYPES):
            lowerer.diags.error(
                "KLE0106",
                f"`dequant_affine` quantized value must be numeric, got '{q_dt}'.",
                expr.args[0].span,
                [FixHint(summary="Pass an unpacked integer nibble (u32) or float value as the first argument.")],
            )
            return None, None
        if s_dt not in _FLOAT_DTYPES or b_dt not in _FLOAT_DTYPES:
            lowerer.diags.error(
                "KLE0106",
                f"`dequant_affine` scale and bias must be floating-point (f32/f16/bf16), got '{s_dt}' and '{b_dt}'.",
                expr.span,
                [FixHint(summary="Pass f32, f16, or bf16 scale and bias tensors/scalars.")],
            )
            return None, None
        dst = lowerer._fresh_ssa()
        lowerer.body_ops.append(
            {
                "dst": dst,
                "op": "dequant_affine",
                "args": [q_ssa, s_ssa, b_ssa],
                "attrs": {"out_dtype": "f32"},
                "dtype": "f32",
            }
        )
        return dst, "f32"

    if callee == "popcount":
        if len(expr.args) != 1:
            lowerer.diags.error(
                "KLE0108",
                f"`popcount` expects 1 integer argument, got {len(expr.args)}.",
                expr.span,
                [FixHint(summary="Call `popcount(x)` on an integer value.")],
            )
            return None, None
        x_ssa, x_dt = lowerer._check_expr(expr.args[0], env, expected=expected)
        if x_dt is None:
            return None, None
        if x_dt not in _INT_DTYPES:
            lowerer.diags.error(
                "KLE0106",
                f"`popcount` requires an integer operand, got '{x_dt}'.",
                expr.args[0].span,
                [FixHint(summary="Cast operand to u32/i32/u16/u8/i8 before `popcount`.")],
            )
            return None, None
        dst = lowerer._fresh_ssa()
        lowerer.body_ops.append(
            {
                "dst": dst,
                "op": "popcount",
                "args": [x_ssa],
                "attrs": {},
                "dtype": x_dt,
            }
        )
        return dst, x_dt

    return None


def check_tile_dequant_q4(lowerer: Any, stmt: TileOpStmt, env: dict[str, str], *, in_parallel: bool) -> bool:
    """Validate `tile_dequant_q4(sb, w_packed, scales, biases, bn, kt, BN, BK, N, K, group_size)`."""
    if stmt.op != "tile_dequant_q4":
        return False
    if not in_parallel:
        lowerer.diags.error(
            "KLE0112",
            "`tile_dequant_q4` is only valid inside a `parallel` block.",
            stmt.span,
            [FixHint(summary="Move `tile_dequant_q4(...)` inside the `parallel` body.")],
        )
        return True
    if len(stmt.args) != 11:
        lowerer.diags.error(
            "KLE0108",
            f"`tile_dequant_q4` expects 11 arguments (sb, w_packed, scales, biases, n_start, k_start, BN, BK, N, K, group_size), got {len(stmt.args)}.",
            stmt.span,
            [
                FixHint(
                    summary="Call `tile_dequant_q4(sb, w_packed, scales, biases, bn, kt, 64, 32, N, K, 64);`."
                )
            ],
        )
        return True

    sb_e, w_e, sc_e, bi_e, n_off_e, k_off_e, bn_e, bk_e, n_bnd_e, k_bnd_e, gs_e = stmt.args

    if not isinstance(sb_e, IdentExpr) or sb_e.name not in lowerer.shared_buffers:
        lowerer.diags.error(
            "KLE0103",
            "`tile_dequant_q4` destination must be a declared 2D/3D `shared` float buffer.",
            sb_e.span,
            [FixHint(summary="Declare `shared sb: tensor<f16>[32, 64];` before `tile_dequant_q4`.")],
        )
        return True
    sh_dims = lowerer.shared_dims.get(sb_e.name, ())
    if len(sh_dims) not in (2, 3):
        lowerer.diags.error(
            "KLE0104",
            f"`tile_dequant_q4` target '{sb_e.name}' must be a 2D (or 3D double-buffered) `shared` buffer, got shape {list(sh_dims)}.",
            sb_e.span,
            [FixHint(summary=f"Declare `shared {sb_e.name}: tensor<f16>[BK, BN];`.")],
        )
        return True
    sh_dt = lowerer.shared_buffers[sb_e.name][0]
    if sh_dt not in _FLOAT_DTYPES:
        lowerer.diags.error(
            "KLE0106",
            f"`tile_dequant_q4` shared destination '{sb_e.name}' must have a floating-point dtype (f16/bf16/f32), got '{sh_dt}'.",
            sb_e.span,
            [FixHint(summary="Use `f16` or `f32` for the dequantized shared weight tile.")],
        )
        return True

    # Validate w_packed (2D u32), scales (2D float), biases (2D float)
    for label, arg, req_type in (
        ("w_packed", w_e, "u32"),
        ("scales", sc_e, "float"),
        ("biases", bi_e, "float"),
    ):
        if not isinstance(arg, IdentExpr) or arg.name not in lowerer.buffers:
            lowerer.diags.error(
                "KLE0103",
                f"`tile_dequant_q4` {label} argument must be a declared `in`/`inout` 2D tensor parameter.",
                arg.span,
                [FixHint(summary=f"Pass a 2D `in` tensor parameter for `{label}`.")],
            )
            return True
        buf = lowerer.buffers[arg.name]
        if buf.access == "write" or len(buf.dims) != 2:
            lowerer.diags.error(
                "KLE0105",
                f"`tile_dequant_q4` {label} tensor '{buf.name}' must be a readable 2D tensor.",
                arg.span,
                [FixHint(summary=f"Declare `{buf.name}` as a 2D `in` tensor.")],
            )
            return True
        bdt = lowerer._resolve_type(buf.dtype.name, buf.dtype.span)
        if req_type == "u32" and bdt != "u32":
            lowerer.diags.error(
                "KLE0106",
                f"`tile_dequant_q4` packed weights '{buf.name}' must have dtype `u32`, got '{bdt}'.",
                arg.span,
                [FixHint(summary="Declare packed 4-bit weights as `in tensor<u32>[N, K_packed]`.")],
            )
            return True
        if req_type == "float" and bdt not in _FLOAT_DTYPES:
            lowerer.diags.error(
                "KLE0106",
                f"`tile_dequant_q4` {label} tensor '{buf.name}' must have a floating-point dtype, got '{bdt}'.",
                arg.span,
                [FixHint(summary=f"Declare `{label}` with dtype `bf16`, `f16`, `f32`, or generic `T`.")],
            )
            return True

    if not isinstance(bn_e, NumberLit) or bn_e.is_float or int(bn_e.value) <= 0:
        lowerer.diags.error(
            "KLE0114",
            "`tile_dequant_q4` BN tile size must be a positive integer multiple of 8.",
            bn_e.span,
            [FixHint(summary="Pass a positive multiple of 8 (e.g. 64) for BN.")],
        )
        return True
    if not isinstance(bk_e, NumberLit) or bk_e.is_float or int(bk_e.value) <= 0 or int(bk_e.value) % 8 != 0:
        lowerer.diags.error(
            "KLE0114",
            "`tile_dequant_q4` BK tile size must be a positive integer multiple of 8 (8 nibbles per u32 word).",
            bk_e.span,
            [FixHint(summary="Pass a positive multiple of 8 (e.g. 16, 32, or 64) for BK.")],
        )
        return True
    if not isinstance(gs_e, NumberLit) or gs_e.is_float or int(gs_e.value) not in _VALID_GROUP_SIZES:
        lowerer.diags.error(
            "KLE0114",
            "`tile_dequant_q4` group_size must be a compile-time integer in {32, 64, 128}.",
            gs_e.span,
            [FixHint(summary="Pass `64` for MLX affine 4-bit group_size=64.")],
        )
        return True

    bn_val = int(bn_e.value)
    bk_val = int(bk_e.value)
    gs_val = int(gs_e.value)
    tile_r, tile_c = sh_dims[-2], sh_dims[-1]
    if bk_val > tile_r or bn_val > tile_c:
        lowerer.diags.error(
            "KLE0112",
            f"`tile_dequant_q4` shape [BK={bk_val}, BN={bn_val}] exceeds shared tile '{sb_e.name}' [{tile_r}, {tile_c}].",
            stmt.span,
            [FixHint(summary=f"Declare `shared {sb_e.name}: tensor<{sh_dt}>[{bk_val}, {bn_val}];`.")],
        )
        return True

    n_off_ssa, _ = lowerer._check_expr(n_off_e, env, expected="u32")
    k_off_ssa, _ = lowerer._check_expr(k_off_e, env, expected="u32")
    lowerer._check_expr(n_bnd_e, env, expected="u32")
    lowerer._check_expr(k_bnd_e, env, expected="u32")

    assert isinstance(w_e, IdentExpr) and isinstance(sc_e, IdentExpr) and isinstance(bi_e, IdentExpr)
    lowerer.has_tiled_2d = True
    lowerer.has_qmm = True
    lowerer.qmm_meta = {
        "sb": sb_e.name,
        "sb_dtype": sh_dt,
        "w_packed": w_e.name,
        "scales": sc_e.name,
        "biases": bi_e.name,
        "bn": bn_val,
        "bk": bk_val,
        "group_size": gs_val,
        "double_buffered": len(sh_dims) == 3,
    }

    # Lower to Contract v0.2 packed_loads + group_scales_biases IR ops
    w_word = lowerer._fresh_ssa()
    sc_val = lowerer._fresh_ssa()
    bi_val = lowerer._fresh_ssa()
    q_val = lowerer._fresh_ssa()
    sc_dt = lowerer._resolve_type(lowerer.buffers[sc_e.name].dtype.name, lowerer.buffers[sc_e.name].dtype.span) or "bf16"
    lowerer.body_ops.append(
        {
            "dst": w_word,
            "op": "packed_load_u4",
            "args": [w_e.name, n_off_ssa or "bn", k_off_ssa or "kt"],
            "attrs": {"elems_per_word": 8, "word_dtype": "u32"},
            "dtype": "u32",
        }
    )
    lowerer.body_ops.append(
        {
            "dst": sc_val,
            "op": "group_scale_load",
            "args": [sc_e.name, n_off_ssa or "bn", k_off_ssa or "kt"],
            "attrs": {"group_size": gs_val},
            "dtype": sc_dt,
        }
    )
    lowerer.body_ops.append(
        {
            "dst": bi_val,
            "op": "group_bias_load",
            "args": [bi_e.name, n_off_ssa or "bn", k_off_ssa or "kt"],
            "attrs": {"group_size": gs_val},
            "dtype": sc_dt,
        }
    )
    lowerer.body_ops.append(
        {
            "dst": q_val,
            "op": "unpack_bits",
            "args": [w_word, "lane"],
            "attrs": {"bits": 4, "signed": False},
            "dtype": "u32",
        }
    )
    lowerer.body_ops.append(
        {
            "dst": sb_e.name,
            "op": "dequant_affine",
            "args": [q_val, sc_val, bi_val],
            "attrs": {"out_dtype": sh_dt, "bn": bn_val, "bk": bk_val, "group_size": gs_val},
            "dtype": sh_dt,
        }
    )
    return True
