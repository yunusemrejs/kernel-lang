"""M4 MSL codegen, GemmTuneConfig, and GemmTuneSpace for 2D blocked simdgroup_matrix MMA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from lang.ast import (
    BarrierStmt,
    ForStmt,
    IdentExpr,
    IfStmt,
    LetStmt,
    ParallelStmt,
    SharedDecl,
    SimdgroupLoadExpr,
    SimdgroupOpStmt,
    SimdgroupZerosExpr,
    Stmt,
    TileOpStmt,
    TileZerosExpr,
)
from lang.ir_m3 import APPLE7_MAX_SHARED_BYTES

GEMM_METAL_HEADER_BASE = """#include <metal_stdlib>
#include <metal_simdgroup_matrix>

template <typename T, bool Bf16PromoteFp32>
struct _KlGemmTraits {
    using tg_t = float;
    using sg_t = float;
    enum : uint { pad = 4u, is_promote_bf16 = 0u };
};

template <bool Bf16PromoteFp32>
struct _KlGemmTraits<half, Bf16PromoteFp32> {
    using tg_t = half;
    using sg_t = half;
    enum : uint { pad = 8u, is_promote_bf16 = 0u };
};

template <>
struct _KlGemmTraits<bfloat16_t, true> {
    using tg_t = float;
    using sg_t = float;
    enum : uint { pad = 4u, is_promote_bf16 = 1u };
};

template <>
struct _KlGemmTraits<bfloat16_t, false> {
    using tg_t = bfloat16_t;
    using sg_t = bfloat16_t;
    enum : uint { pad = 8u, is_promote_bf16 = 0u };
};

template <typename VecT, typename DstT, typename SrcT>
inline void _kl_copy_vec(threadgroup DstT* dst, const device SrcT* src) {
    *(reinterpret_cast<threadgroup VecT*>(dst)) = *(reinterpret_cast<const device VecT*>(src));
}
template <typename VecT, typename DstT, typename SrcT>
inline void _kl_copy_vec(threadgroup DstT* dst, const constant SrcT* src) {
    *(reinterpret_cast<threadgroup VecT*>(dst)) = *(reinterpret_cast<const constant VecT*>(src));
}

template <typename SrcT>
inline float4 _kl_load_float4(const device SrcT* src) {
    return float4(float(src[0]), float(src[1]), float(src[2]), float(src[3]));
}
template <typename SrcT>
inline float4 _kl_load_float4(const constant SrcT* src) {
    return float4(float(src[0]), float(src[1]), float(src[2]), float(src[3]));
}
inline float4 _kl_load_float4(const device half* src) {
    return float4(*(reinterpret_cast<const device half4*>(src)));
}
inline float4 _kl_load_float4(const constant half* src) {
    return float4(*(reinterpret_cast<const constant half4*>(src)));
}
inline float4 _kl_load_float4(const device bfloat16_t* src) {
    return float4(*(reinterpret_cast<const device bfloat4*>(src)));
}
inline float4 _kl_load_float4(const constant bfloat16_t* src) {
    return float4(*(reinterpret_cast<const constant bfloat4*>(src)));
}
inline float4 _kl_load_float4(const device float* src) {
    return *(reinterpret_cast<const device float4*>(src));
}
inline float4 _kl_load_float4(const constant float* src) {
    return *(reinterpret_cast<const constant float4*>(src));
}
"""


def _dtype_tg_bytes(dtype: str, bf16_tg_fp32: bool) -> tuple[int, int]:
    """Return (tg_elem_bytes, row_pad_elems) for 16-byte-aligned bank-conflict-free TG tiles."""
    dt = dtype.lower()
    if dt in ("f16", "fp16", "float16", "half"):
        return 2, 8
    if dt in ("bf16", "bfloat16", "bfloat"):
        return (4, 4) if bf16_tg_fp32 else (2, 8)
    return 4, 4


@dataclass(frozen=True)
class GemmTuneConfig:
    """Compile-time / launch-time tuning configuration for Apple7 2D blocked simdgroup MMA GEMM."""

    bm: int = 32
    bn: int = 32
    bk: int = 16
    wm: int = 2
    wn: int = 2
    double_buffer: bool = False
    swizzle: int = 1
    bf16_tg_fp32: bool = True
    split_m1: bool = True

    @property
    def num_simdgroups(self) -> int:
        return self.wm * self.wn

    @property
    def tg_size(self) -> int:
        return self.wm * self.wn * 32

    @property
    def tm(self) -> int:
        return self.bm // (self.wm * 8)

    @property
    def tn(self) -> int:
        return self.bn // (self.wn * 8)

    def sram_bytes(self, dtype: str = "fp16") -> int:
        """Exact Apple7 threadgroup SRAM bytes (tile buffers aliased with epilogue & M=1 scratch)."""
        bpe, pad = _dtype_tg_bytes(dtype, self.bf16_tg_fp32)
        sa_elems = self.bm * (self.bk + pad)
        sb_elems = self.bk * (self.bn + pad)
        nb = 2 if self.double_buffer else 1
        tile_bytes = nb * (sa_elems + sb_elems) * bpe
        epilogue_bytes = self.num_simdgroups * 64 * 4
        m1_bytes = self.tg_size * 16 if self.split_m1 else 0
        raw = max(tile_bytes, epilogue_bytes, m1_bytes)
        # Round up to 16-byte alignment
        return ((raw + 15) // 16) * 16

    def fits_apple7_sram(self, dtype: str = "fp16") -> bool:
        return self.sram_bytes(dtype) <= APPLE7_MAX_SHARED_BYTES

    def validate(self, dtype: str | None = None) -> None:
        for name, val in (("bm", self.bm), ("bn", self.bn), ("bk", self.bk)):
            if val < 8 or val % 8 != 0:
                raise ValueError(f"{name} must be a positive multiple of 8, got {val}")
        if self.wm < 1 or self.wn < 1:
            raise ValueError(f"wm and wn must be >= 1, got ({self.wm}, {self.wn})")
        if self.tg_size > 1024:
            raise ValueError(f"Threadgroup size {self.tg_size} exceeds Apple7 max 1024")
        if self.bm % (self.wm * 8) != 0:
            raise ValueError(f"bm={self.bm} must be divisible by wm*8={self.wm * 8}")
        if self.bn % (self.wn * 8) != 0:
            raise ValueError(f"bn={self.bn} must be divisible by wn*8={self.wn * 8}")
        if self.swizzle < 1:
            raise ValueError(f"swizzle must be >= 1, got {self.swizzle}")
        if dtype is not None and not self.fits_apple7_sram(dtype):
            raise ValueError(
                f"GemmTuneConfig {self} requires {self.sram_bytes(dtype)} bytes threadgroup SRAM "
                f"for {dtype}, exceeding Apple7 32 KB limit ({APPLE7_MAX_SHARED_BYTES} bytes)"
            )

    def label(self) -> str:
        db = "db" if self.double_buffer else "sb"
        bf = "fp32tg" if self.bf16_tg_fp32 else "bf8x8"
        return f"{self.bm}x{self.bn}x{self.bk}_sg{self.wm}x{self.wn}_{db}_sw{self.swizzle}_{bf}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "bm": self.bm,
            "bn": self.bn,
            "bk": self.bk,
            "wm": self.wm,
            "wn": self.wn,
            "double_buffer": self.double_buffer,
            "swizzle": self.swizzle,
            "bf16_tg_fp32": self.bf16_tg_fp32,
            "split_m1": self.split_m1,
            "tg_size": self.tg_size,
            "sram_bytes_fp16": self.sram_bytes("fp16"),
            "sram_bytes_bf16": self.sram_bytes("bf16"),
        }


DEFAULT_GEMM_TUNE_CONFIG = GemmTuneConfig(
    bm=32, bn=32, bk=16, wm=2, wn=2, double_buffer=False, swizzle=1, bf16_tg_fp32=True, split_m1=True
)


def build_gemm_search_space(dtype: str = "fp16") -> list[GemmTuneConfig]:
    """Construct a concrete, Apple7 32 KB SRAM-validated GEMM search space (18-24 configs)."""
    # Candidate (bm, bn, wm, wn) shapes covering small, medium, and large compute tiles
    tile_layouts: list[tuple[int, int, int, int]] = [
        (32, 32, 2, 2),
        (32, 64, 2, 2),
        (64, 32, 2, 2),
        (64, 64, 2, 2),
        (64, 64, 4, 2),
        (64, 64, 2, 4),
        (64, 128, 2, 4),
        (128, 64, 4, 2),
    ]
    # For bf16 with fp32 TG promotion, 64x64 with 2x2 has TM=4,TN=4 float8x8 (register spill cliff on Apple7).
    # Keep 2x2 only for <= 32x64 / 64x32 on bf16, and add 4x4 (TM=2,TN=2) for 64x128/128x64!
    if dtype.lower() in ("bf16", "bfloat16"):
        tile_layouts = [
            (32, 32, 2, 2),
            (32, 64, 2, 2),
            (64, 32, 2, 2),
            (64, 64, 4, 2),
            (64, 64, 2, 4),
            (64, 64, 4, 4),
            (64, 128, 4, 4),
            (128, 64, 4, 4),
        ]

    configs: list[GemmTuneConfig] = []
    seen: set[GemmTuneConfig] = set()
    # Always include exact default config first
    if DEFAULT_GEMM_TUNE_CONFIG.fits_apple7_sram(dtype):
        configs.append(DEFAULT_GEMM_TUNE_CONFIG)
        seen.add(DEFAULT_GEMM_TUNE_CONFIG)

    for bm, bn, wm, wn in tile_layouts:
        for bk in (16, 32):
            for dbl in (False, True):
                sw = 1 if (bm == 32 and bn == 32) else 4
                cfg = GemmTuneConfig(
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    wm=wm,
                    wn=wn,
                    double_buffer=dbl,
                    swizzle=sw,
                    bf16_tg_fp32=True,
                    split_m1=True,
                )
                if cfg.fits_apple7_sram(dtype) and cfg not in seen:
                    configs.append(cfg)
                    seen.add(cfg)
    return configs


def _extract_gemm_buffers(ir: Any, p_stmt: ParallelStmt) -> tuple[str, str, str]:
    """Extract (a_buf, b_buf, c_buf) names from a verified GEMM KernelIR."""
    in_bufs = [b["name"] for b in ir.buffers if b["access"] in ("read", "read_write")]
    out_bufs = [b["name"] for b in ir.buffers if b["access"] == "write"]
    if len(in_bufs) < 2 or len(out_bufs) < 1:
        raise ValueError(f"GEMM kernel '{ir.name}' requires >= 2 input tensors and >= 1 output tensor")
    return in_bufs[0], in_bufs[1], out_bufs[0]


def _pick_vec_elems(rows: int, cols: int, tg: int, max_ve: int) -> int:
    for v in (8, 4, 2, 1):
        if v <= max_ve and cols % v == 0 and (rows * cols) % (tg * v) == 0:
            return v
    return 1


def _emit_coop_tile_load_fast(
    buf_var: str,
    kt_var: str,
    mat_name: str,
    is_a: bool,
    BM: int,
    BN: int,
    BK: int,
    tg: int,
) -> list[str]:
    """Emit zero-branch vectorized cooperative load for aligned in-bounds tiles."""
    rows = BM if is_a else BK
    cols = BK if is_a else BN
    sa_or_sb = "Sa" if is_a else "Sb"
    ld_expr = "_SA_LD" if is_a else "_SB_LD"
    row_base = "bm" if is_a else kt_var
    col_base = kt_var if is_a else "bn"
    row_stride = "K" if is_a else "N"

    ve2 = _pick_vec_elems(rows, cols, tg, 8)
    ve4 = _pick_vec_elems(rows, cols, tg, 4)
    vmap2 = {8: "uint4", 4: "uint2", 2: "uint", 1: "ushort"}

    lines: list[str] = ["        if constexpr (sizeof(_tg_t) == 2u) {"]
    na2 = (rows * cols) // (tg * ve2)
    rv2 = cols // ve2
    vt2 = vmap2[ve2]
    for k in range(na2):
        idx = f"(tid + {k * tg}u)" if k > 0 else "tid"
        lines.append("            {")
        lines.append(f"                const uint _r = {idx} / {rv2}u;")
        lines.append(f"                const uint _c = ({idx} % {rv2}u) * {ve2}u;")
        lines.append(
            f"                _kl_copy_vec<{vt2}>(&{sa_or_sb}[{buf_var} * _{sa_or_sb}_STRIDE + _r * {ld_expr} + _c], "
            f"{mat_name} + ({row_base} + _r) * {row_stride} + ({col_base} + _c));"
        )
        lines.append("            }")
    lines.append("        } else {")
    na4 = (rows * cols) // (tg * ve4)
    rv4 = cols // ve4
    for k in range(na4):
        idx = f"(tid + {k * tg}u)" if k > 0 else "tid"
        lines.append("            {")
        lines.append(f"                const uint _r = {idx} / {rv4}u;")
        lines.append(f"                const uint _c = ({idx} % {rv4}u) * {ve4}u;")
        if ve4 == 4:
            lines.append(
                f"                *(reinterpret_cast<threadgroup float4*>(&{sa_or_sb}[{buf_var} * _{sa_or_sb}_STRIDE + _r * {ld_expr} + _c])) = "
                f"_kl_load_float4({mat_name} + ({row_base} + _r) * {row_stride} + ({col_base} + _c));"
            )
        else:
            lines.append(
                f"                for (uint _e = 0u; _e < {ve4}u; ++_e) {{"
                f" {sa_or_sb}[{buf_var} * _{sa_or_sb}_STRIDE + _r * {ld_expr} + _c + _e] = static_cast<_tg_t>({mat_name}[({row_base} + _r) * {row_stride} + ({col_base} + _c + _e)]); }}"
            )
        lines.append("            }")
    lines.append("        }")
    return lines


def _emit_coop_tile_load_masked(
    buf_var: str,
    kt_var: str,
    mat_name: str,
    is_a: bool,
    BM: int,
    BN: int,
    BK: int,
    tg: int,
) -> list[str]:
    """Emit exact OOB-masked cooperative load with zero padding for edge/odd tiles."""
    rows = BM if is_a else BK
    cols = BK if is_a else BN
    sa_or_sb = "Sa" if is_a else "Sb"
    ld_expr = "_SA_LD" if is_a else "_SB_LD"
    row_base = "bm" if is_a else kt_var
    col_base = kt_var if is_a else "bn"
    row_bound = "M" if is_a else "K"
    col_bound = "K" if is_a else "N"
    row_stride = "K" if is_a else "N"
    return [
        f"        for (uint _idx = tid; _idx < {rows * cols}u; _idx += {tg}u) {{",
        f"            const uint _r = _idx / {cols}u;",
        f"            const uint _c = _idx % {cols}u;",
        f"            const uint _gr = {row_base} + _r;",
        f"            const uint _gc = {col_base} + _c;",
        f"            {sa_or_sb}[{buf_var} * _{sa_or_sb}_STRIDE + _r * {ld_expr} + _c] = "
        f"(_gr < {row_bound} && _gc < {col_bound}) ? static_cast<_tg_t>({mat_name}[_gr * {row_stride} + _gc]) : static_cast<_tg_t>(0.0f);",
        "        }",
    ]


def emit_gemm_kernel(
    emitter: Any,
    p_stmt: ParallelStmt,
    gemm_cfg: GemmTuneConfig,
) -> tuple[str, str]:
    """Emit (header, body_source) for a 2D blocked threadgroup + simdgroup_matrix MMA GEMM kernel."""
    gemm_cfg.validate()
    a_buf, b_buf, c_buf = _extract_gemm_buffers(emitter.ir, p_stmt)

    BM, BN, BK = gemm_cfg.bm, gemm_cfg.bn, gemm_cfg.bk
    WM, WN = gemm_cfg.wm, gemm_cfg.wn
    TM, TN = gemm_cfg.tm, gemm_cfg.tn
    tg = gemm_cfg.tg_size
    nb = 2 if gemm_cfg.double_buffer else 1
    bf16_flag = "true" if gemm_cfg.bf16_tg_fp32 else "false"
    # Determine Metal element type symbol (either template param `T` or concrete `half`/`bfloat16_t`/`float`)
    in_meta = emitter.buffers[a_buf]
    elem_mt = emitter._metal_type(in_meta["generic_dtype"])
    out_mt = emitter._metal_type(emitter.buffers[c_buf]["generic_dtype"])

    lines: list[str] = []
    lines.extend(emitter._emit_dim_and_scalar_prolog())
    lines.append(f"using _Traits = _KlGemmTraits<{elem_mt}, {bf16_flag}>;")
    lines.append("using _tg_t = typename _Traits::tg_t;")
    lines.append("using _sg_t = typename _Traits::sg_t;")
    lines.append("constexpr uint _PAD = _Traits::pad;")
    lines.append(f"constexpr uint _SA_LD = {BK}u + _PAD;")
    lines.append(f"constexpr uint _SB_LD = {BN}u + _PAD;")
    lines.append(f"constexpr uint _Sa_STRIDE = {BM}u * _SA_LD;")
    lines.append(f"constexpr uint _Sb_STRIDE = {BK}u * _SB_LD;")
    lines.append(f"constexpr uint _TILE_BYTES = {nb}u * (_Sa_STRIDE + _Sb_STRIDE) * sizeof(_tg_t);")
    lines.append(f"constexpr uint _EPI_BYTES = {WM * WN * 64}u * sizeof(float);")
    m1_bytes = tg * 16 if gemm_cfg.split_m1 else 0
    lines.append(f"constexpr uint _M1_BYTES = {m1_bytes}u;")
    lines.append("constexpr uint _RAW_BYTES = ((_TILE_BYTES > _EPI_BYTES ? _TILE_BYTES : _EPI_BYTES) > _M1_BYTES ? (_TILE_BYTES > _EPI_BYTES ? _TILE_BYTES : _EPI_BYTES) : _M1_BYTES);")
    lines.append("threadgroup ulong2 _tg_raw[(_RAW_BYTES + 15u) / 16u];")
    lines.append("")
    lines.append("const uint tid = thread_position_in_threadgroup.x;")

    # Optional M=1 split-K vectorized matvec fast-path for memory-bandwidth-bound decode (M=1)
    if gemm_cfg.split_m1 and BN % 4 == 0 and tg >= (BN // 4):
        n_groups = BN // 4
        k_splits = tg // n_groups
        lines.append(f"if (M == 1u && (N & 3u) == 0u && K >= 64u) {{")
        lines.append(f"    const uint _bn_m1 = threadgroup_position_in_grid.x * {BN}u;")
        lines.append(f"    const uint _kz = tid / {n_groups}u;")
        lines.append(f"    const uint _ng = tid % {n_groups}u;")
        lines.append("    const uint _col = _bn_m1 + _ng * 4u;")
        lines.append("    float4 _acc4 = float4(0.0f);")
        lines.append("    if (_col + 4u <= N) {")
        lines.append(f"        for (uint _k = _kz; _k < K; _k += {k_splits}u) {{")
        lines.append(f"            const float _av = static_cast<float>({a_buf}[_k]);")
        lines.append(f"            _acc4 += _av * _kl_load_float4({b_buf} + _k * N + _col);")
        lines.append("        }")
        lines.append("    }")
        lines.append("    threadgroup float4* _m1_smem = reinterpret_cast<threadgroup float4*>(_tg_raw);")
        lines.append(f"    _m1_smem[_kz * {n_groups}u + _ng] = _acc4;")
        lines.append("    threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
        lines.append("    if (_kz == 0u && _col + 4u <= N) {")
        lines.append("        float4 _sum4 = _m1_smem[_ng];")
        lines.append("        #pragma unroll")
        lines.append(f"        for (uint _s = 1u; _s < {k_splits}u; ++_s) {{ _sum4 += _m1_smem[_s * {n_groups}u + _ng]; }}")
        lines.append(f"        {c_buf}[_col + 0u] = static_cast<{out_mt}>(_sum4.x);")
        lines.append(f"        {c_buf}[_col + 1u] = static_cast<{out_mt}>(_sum4.y);")
        lines.append(f"        {c_buf}[_col + 2u] = static_cast<{out_mt}>(_sum4.z);")
        lines.append(f"        {c_buf}[_col + 3u] = static_cast<{out_mt}>(_sum4.w);")
        lines.append("    }")
        lines.append("    return;")
        lines.append("}")
        lines.append("")

    # 2D tile coordinates with optional L2 panel swizzling
    if gemm_cfg.swizzle > 1:
        sw = gemm_cfg.swizzle
        lines.append("const uint _nx = threadgroups_per_grid.x;")
        lines.append("const uint _ny = threadgroups_per_grid.y;")
        lines.append("const uint _lin = threadgroup_position_in_grid.y * _nx + threadgroup_position_in_grid.x;")
        lines.append(f"const uint _sw = {sw}u;")
        lines.append("const uint _panel_size = _ny * _sw;")
        lines.append("const uint _panel = _lin / _panel_size;")
        lines.append("const uint _in_panel = _lin % _panel_size;")
        lines.append("const uint _cols_this = metal::min(_sw, _nx - _panel * _sw);")
        lines.append("const uint _gx = _panel * _sw + (_in_panel % _cols_this);")
        lines.append("const uint _gy = _in_panel / _cols_this;")
        lines.append(f"const uint bm = _gy * {BM}u;")
        lines.append(f"const uint bn = _gx * {BN}u;")
    else:
        lines.append(f"const uint bm = threadgroup_position_in_grid.y * {BM}u;")
        lines.append(f"const uint bn = threadgroup_position_in_grid.x * {BN}u;")

    lines.append("const uint sid = simdgroup_index_in_threadgroup;")
    lines.append(f"const uint sg_m = (sid / {WN}u) * {TM * 8}u;")
    lines.append(f"const uint sg_n = (sid % {WN}u) * {TN * 8}u;")
    lines.append("threadgroup _tg_t* Sa = reinterpret_cast<threadgroup _tg_t*>(_tg_raw);")
    lines.append(f"threadgroup _tg_t* Sb = Sa + {nb}u * _Sa_STRIDE;")
    lines.append("")
    lines.append(f"metal::simdgroup_float8x8 acc[{TM}][{TN}];")
    lines.append("#pragma unroll")
    lines.append(f"for (uint _i = 0u; _i < {TM}u; ++_i) {{")
    lines.append("    #pragma unroll")
    lines.append(f"    for (uint _j = 0u; _j < {TN}u; ++_j) {{")
    lines.append("        acc[_i][_j] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);")
    lines.append("    }")
    lines.append("}")
    lines.append("")

    compute_lines: list[str] = [
        "        #pragma unroll",
        f"        for (uint _kk = 0u; _kk < {BK}u; _kk += 8u) {{",
        f"            metal::simdgroup_matrix<_sg_t, 8, 8> _fa[{TM}];",
        f"            metal::simdgroup_matrix<_sg_t, 8, 8> _fb[{TN}];",
        "            #pragma unroll",
        f"            for (uint _i = 0u; _i < {TM}u; ++_i) {{",
        "                metal::simdgroup_load(_fa[_i], &Sa[_cbuf * _Sa_STRIDE + (sg_m + _i * 8u) * _SA_LD + _kk], _SA_LD, ulong2(0, 0), false);",
        "            }",
        "            #pragma unroll",
        f"            for (uint _j = 0u; _j < {TN}u; ++_j) {{",
        "                metal::simdgroup_load(_fb[_j], &Sb[_cbuf * _Sb_STRIDE + _kk * _SB_LD + (sg_n + _j * 8u)], _SB_LD, ulong2(0, 0), false);",
        "            }",
        "            #pragma unroll",
        f"            for (uint _i = 0u; _i < {TM}u; ++_i) {{",
        "                #pragma unroll",
        f"                for (uint _j = 0u; _j < {TN}u; ++_j) {{",
        "                    metal::simdgroup_multiply_accumulate(acc[_i][_j], _fa[_i], _fb[_j], acc[_i][_j]);",
        "                }",
        "            }",
        "        }",
    ]

    lines.append(f"const bool _fast_k = (bm + {BM}u <= M) && (bn + {BN}u <= N) && ((K % {BK}u) == 0u) && ((K & 7u) == 0u) && ((N & 7u) == 0u);")
    lines.append("if (_fast_k) {")
    if gemm_cfg.double_buffer:
        lines.append("    if (K > 0u) {")
        lines.append("        uint _cbuf = 0u;")
        lines.append("        {")
        lines.append("            const uint _wbuf = 0u;")
        lines.append("            const uint _kt0 = 0u;")
        lines.extend(_emit_coop_tile_load_fast("_wbuf", "_kt0", a_buf, True, BM, BN, BK, tg))
        lines.extend(_emit_coop_tile_load_fast("_wbuf", "_kt0", b_buf, False, BM, BN, BK, tg))
        lines.append("        }")
        lines.append("        threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
        lines.append(f"        for (uint _next_kt = {BK}u; _next_kt < K; _next_kt += {BK}u) {{")
        lines.append("            const uint _wbuf = 1u - _cbuf;")
        lines.extend(_emit_coop_tile_load_fast("_wbuf", "_next_kt", a_buf, True, BM, BN, BK, tg))
        lines.extend(_emit_coop_tile_load_fast("_wbuf", "_next_kt", b_buf, False, BM, BN, BK, tg))
        lines.extend(compute_lines)
        lines.append("            threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
        lines.append("            _cbuf = _wbuf;")
        lines.append("        }")
        lines.extend(compute_lines)
        lines.append("    }")
    else:
        lines.append("    const uint _cbuf = 0u;")
        lines.append(f"    for (uint _kt = 0u; _kt < K; _kt += {BK}u) {{")
        lines.extend(_emit_coop_tile_load_fast("0u", "_kt", a_buf, True, BM, BN, BK, tg))
        lines.extend(_emit_coop_tile_load_fast("0u", "_kt", b_buf, False, BM, BN, BK, tg))
        lines.append("        threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
        lines.extend(compute_lines)
        lines.append("        threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
        lines.append("    }")
    lines.append("} else {")
    lines.append("    const uint _cbuf = 0u;")
    lines.append(f"    for (uint _kt = 0u; _kt < K; _kt += {BK}u) {{")
    lines.extend(_emit_coop_tile_load_masked("0u", "_kt", a_buf, True, BM, BN, BK, tg))
    lines.extend(_emit_coop_tile_load_masked("0u", "_kt", b_buf, False, BM, BN, BK, tg))
    lines.append("        threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
    lines.extend(compute_lines)
    lines.append("        threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
    lines.append("    }")
    lines.append("}")

    # Bounds-safe epilogue reusing _tg_raw (16-byte aligned, guaranteed >= WM*WN*64 floats)
    lines.append("")
    lines.append("threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
    lines.append("threadgroup float* _sc = reinterpret_cast<threadgroup float*>(_tg_raw);")
    lines.append("const uint _lane = thread_index_in_simdgroup;")
    lines.append("#pragma unroll")
    lines.append(f"for (uint _i = 0u; _i < {TM}u; ++_i) {{")
    lines.append("    #pragma unroll")
    lines.append(f"    for (uint _j = 0u; _j < {TN}u; ++_j) {{")
    lines.append("        metal::simdgroup_store(acc[_i][_j], &_sc[sid * 64u], 8u, ulong2(0, 0), false);")
    lines.append("        simdgroup_barrier(metal::mem_flags::mem_threadgroup);")
    lines.append("        const uint _gr0 = bm + sg_m + _i * 8u;")
    lines.append("        const uint _gc0 = bn + sg_n + _j * 8u;")
    lines.append("        if (_gr0 + 8u <= M && _gc0 + 8u <= N) {")
    lines.append("            const uint _r0 = _lane / 8u;")
    lines.append("            const uint _c0 = _lane % 8u;")
    lines.append(f"            {c_buf}[(_gr0 + _r0) * N + (_gc0 + _c0)] = static_cast<{out_mt}>(_sc[sid * 64u + _lane]);")
    lines.append(f"            {c_buf}[(_gr0 + _r0 + 4u) * N + (_gc0 + _c0)] = static_cast<{out_mt}>(_sc[sid * 64u + _lane + 32u]);")
    lines.append("        } else {")
    lines.append("            for (uint _e = _lane; _e < 64u; _e += 32u) {")
    lines.append("                const uint _gr = _gr0 + (_e / 8u);")
    lines.append("                const uint _gc = _gc0 + (_e % 8u);")
    lines.append("                if (_gr < M && _gc < N) {")
    lines.append(f"                    {c_buf}[_gr * N + _gc] = static_cast<{out_mt}>(_sc[sid * 64u + _e]);")
    lines.append("                }")
    lines.append("            }")
    lines.append("        }")
    lines.append("        simdgroup_barrier(metal::mem_flags::mem_threadgroup);")
    lines.append("    }")
    lines.append("}")

    return GEMM_METAL_HEADER_BASE, "\n".join(lines) + "\n"


def emit_explicit_simdgroup_kernel(emitter: Any, p_stmt: ParallelStmt) -> tuple[str, str]:
    """Emit MSL for kernels written directly with explicit 8x8 `simdgroup_zeros/load/mma/store`."""
    header = "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\n"
    lines = emitter._emit_dim_and_scalar_prolog()
    lines.append("const uint _tid = thread_position_in_threadgroup.x;")
    lines.append("const uint _tpg = threads_per_threadgroup.x;")

    if len(p_stmt.vars) == 2:
        t0 = p_stmt.tile_sizes[0] or 8
        t1 = p_stmt.tile_sizes[1] or 8
        lines.append(f"const uint {p_stmt.vars[0]} = threadgroup_position_in_grid.y * {t0}u;")
        lines.append(f"const uint {p_stmt.vars[1]} = threadgroup_position_in_grid.x * {t1}u;")
    else:
        t0 = p_stmt.tile_sizes[0] or 8
        lines.append(f"const uint {p_stmt.vars[0]} = threadgroup_position_in_grid.x * {t0}u;")

    shared_dims: dict[str, tuple[int, ...]] = {}

    def _emit_sg_stmt(st: Stmt, ind: str) -> None:
        if isinstance(st, SharedDecl):
            mt = emitter._metal_type(st.dtype.name)
            emitter.shared_types[st.name] = mt
            shared_dims[st.name] = st.dims
            lines.append(f"{ind}threadgroup {mt} {st.name}[{st.size}];")
        elif isinstance(st, BarrierStmt):
            lines.append(f"{ind}threadgroup_barrier(metal::mem_flags::{st.scope});")
        elif isinstance(st, ForStmt):
            start_s = emitter._emit_expr(st.iter_range.start, {})
            end_s = emitter._emit_expr(st.iter_range.end, {})
            if st.tile_size is not None:
                lines.append(f"{ind}for (uint {st.var} = uint({start_s}); {st.var} < uint({end_s}); {st.var} += {st.tile_size}u) {{")
                for inner in st.body:
                    _emit_sg_stmt(inner, ind + "    ")
                lines.append(f"{ind}}}")
            else:
                lines.append(f"{ind}for (uint {st.var} = uint({start_s}) + _tid; {st.var} < uint({end_s}); {st.var} += _tpg) {{")
                for inner in st.body:
                    _emit_sg_stmt(inner, ind + "    ")
                lines.append(f"{ind}}}")
        elif isinstance(st, TileOpStmt):
            if st.op == "tile_load" and len(st.args) == 9:
                dst_e, src_e, r_e, c_e, rows_e, cols_e, br_e, bc_e, pad_e = st.args
                assert isinstance(dst_e, IdentExpr) and isinstance(src_e, IdentExpr)
                sh_mt = emitter.shared_types.get(dst_e.name, "float")
                rs, cs = emitter._emit_expr(r_e, {}), emitter._emit_expr(c_e, {})
                rows_s, cols_s = emitter._emit_expr(rows_e, {}), emitter._emit_expr(cols_e, {})
                br_s, bc_s = emitter._emit_expr(br_e, {}), emitter._emit_expr(bc_e, {})
                pad_s = emitter._emit_expr(pad_e, {})
                stride_s = str(emitter.buffers[src_e.name]["shape"][1])
                lines.append(f"{ind}for (uint _tk = _tid; _tk < uint({rows_s}) * uint({cols_s}); _tk += _tpg) {{")
                lines.append(f"{ind}    const uint _tr = _tk / uint({cols_s});")
                lines.append(f"{ind}    const uint _tc = _tk % uint({cols_s});")
                lines.append(f"{ind}    const uint _gr = uint({rs}) + _tr;")
                lines.append(f"{ind}    const uint _gc = uint({cs}) + _tc;")
                lines.append(
                    f"{ind}    {dst_e.name}[_tk] = (_gr < uint({br_s}) && _gc < uint({bc_s})) "
                    f"? static_cast<{sh_mt}>({src_e.name}[_gr * {stride_s} + _gc]) : static_cast<{sh_mt}>({pad_s});"
                )
                lines.append(f"{ind}}}")
            elif st.op == "tile_store" and len(st.args) == 8:
                dst_e, src_e, r_e, c_e, rows_e, cols_e, br_e, bc_e = st.args
                assert isinstance(dst_e, IdentExpr) and isinstance(src_e, IdentExpr)
                dst_mt = emitter._metal_type(emitter.buffers[dst_e.name]["generic_dtype"])
                rs, cs = emitter._emit_expr(r_e, {}), emitter._emit_expr(c_e, {})
                rows_s, cols_s = emitter._emit_expr(rows_e, {}), emitter._emit_expr(cols_e, {})
                br_s, bc_s = emitter._emit_expr(br_e, {}), emitter._emit_expr(bc_e, {})
                stride_s = str(emitter.buffers[dst_e.name]["shape"][1])
                lines.append(f"{ind}for (uint _tk = _tid; _tk < uint({rows_s}) * uint({cols_s}); _tk += _tpg) {{")
                lines.append(f"{ind}    const uint _tr = _tk / uint({cols_s});")
                lines.append(f"{ind}    const uint _tc = _tk % uint({cols_s});")
                lines.append(f"{ind}    const uint _gr = uint({rs}) + _tr;")
                lines.append(f"{ind}    const uint _gc = uint({cs}) + _tc;")
                lines.append(f"{ind}    if (_gr < uint({br_s}) && _gc < uint({bc_s})) {{")
                lines.append(f"{ind}        {dst_e.name}[_gr * {stride_s} + _gc] = static_cast<{dst_mt}>({src_e.name}[_tk]);")
                lines.append(f"{ind}    }}")
                lines.append(f"{ind}}}")
        elif isinstance(st, LetStmt):
            if isinstance(st.value, SimdgroupZerosExpr):
                mt = emitter._metal_type(st.value.dtype.name)
                lines.append(f"{ind}metal::simdgroup_matrix<{mt}, 8, 8> {st.name} = metal::make_filled_simdgroup_matrix<{mt}, 8, 8>(static_cast<{mt}>(0.0f));")
            elif isinstance(st.value, SimdgroupLoadExpr):
                mt = emitter._metal_type(st.value.dtype.name)
                assert isinstance(st.value.src, IdentExpr)
                r_s = emitter._emit_expr(st.value.row_off, {})
                c_s = emitter._emit_expr(st.value.col_off, {})
                ld_s = emitter._emit_expr(st.value.ld, {})
                tr_s = "true" if st.value.transpose else "false"
                lines.append(f"{ind}metal::simdgroup_matrix<{mt}, 8, 8> {st.name};")
                lines.append(
                    f"{ind}metal::simdgroup_load({st.name}, &{st.value.src.name}[uint({r_s}) * uint({ld_s}) + uint({c_s})], uint({ld_s}), ulong2(0, 0), {tr_s});"
                )
            else:
                emitter._emit_elementwise_stmt(st, lines, ind, {})
        elif isinstance(st, SimdgroupOpStmt):
            if st.op == "simdgroup_mma":
                if len(st.args) == 3:
                    d_e, a_e, b_e = st.args
                    c_e = d_e
                else:
                    d_e, a_e, b_e, c_e = st.args
                d_s = emitter._emit_expr(d_e, {})
                a_s = emitter._emit_expr(a_e, {})
                b_s = emitter._emit_expr(b_e, {})
                c_s = emitter._emit_expr(c_e, {})
                lines.append(f"{ind}metal::simdgroup_multiply_accumulate({d_s}, {a_s}, {b_s}, {c_s});")
            elif st.op == "simdgroup_store":
                mat_e, dst_e, r_e, c_e, ld_e = st.args[:5]
                assert isinstance(dst_e, IdentExpr)
                mat_s = emitter._emit_expr(mat_e, {})
                r_s = emitter._emit_expr(r_e, {})
                c_s = emitter._emit_expr(c_e, {})
                ld_s = emitter._emit_expr(ld_e, {})
                lines.append(
                    f"{ind}metal::simdgroup_store({mat_s}, &{dst_e.name}[uint({r_s}) * uint({ld_s}) + uint({c_s})], uint({ld_s}), ulong2(0, 0), false);"
                )
        elif isinstance(st, IfStmt):
            cond = emitter._emit_expr(st.cond, {})
            lines.append(f"{ind}if ({cond}) {{")
            for s in st.then_body:
                _emit_sg_stmt(s, ind + "    ")
            if st.else_body:
                lines.append(f"{ind}}} else {{")
                for s in st.else_body:
                    _emit_sg_stmt(s, ind + "    ")
            lines.append(f"{ind}}}")

    for st in p_stmt.body:
        _emit_sg_stmt(st, "")

    return header, "\n".join(lines) + "\n"


def resolve_gemm_grid_and_tg(
    M: int,
    N: int,
    gemm_cfg: GemmTuneConfig,
    runtime_dtype: str,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Compute concrete (grid, threadgroup) for a 2D blocked GEMM kernel and enforce 32 KB SRAM."""
    gemm_cfg.validate(runtime_dtype)
    tg_x = gemm_cfg.tg_size
    tiles_n = max(1, (N + gemm_cfg.bn - 1) // gemm_cfg.bn)
    tiles_m = max(1, (M + gemm_cfg.bm - 1) // gemm_cfg.bm)
    return (tiles_n * tg_x, tiles_m, 1), (tg_x, 1, 1)


__all__ = [
    "DEFAULT_GEMM_TUNE_CONFIG",
    "GEMM_METAL_HEADER_BASE",
    "GemmTuneConfig",
    "build_gemm_search_space",
    "emit_explicit_simdgroup_kernel",
    "emit_gemm_kernel",
    "resolve_gemm_grid_and_tg",
]
