"""M5 MSL codegen & QmmTuneConfig for 4-bit affine quantized matmul (MLX format, group_size=64)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lang.ast import ParallelStmt
from lang.ir_m3 import APPLE7_MAX_SHARED_BYTES

QMM_METAL_HEADER = """#include <metal_stdlib>
#include <metal_simdgroup_matrix>

template <typename T, bool ForceFp32Tg>
struct _KlQmmTraits {
    using tg_t = float;
    using vec4_t = float4;
};

template <>
struct _KlQmmTraits<half, false> {
    using tg_t = half;
    using vec4_t = half4;
};

template <>
struct _KlQmmTraits<bfloat16_t, false> {
    using tg_t = half;
    using vec4_t = half4;
};

template <typename DstVec4, typename SrcT>
inline DstVec4 _kl_qmm_load4(const device SrcT* p) {
    return DstVec4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
template <typename DstVec4, typename SrcT>
inline DstVec4 _kl_qmm_load4(const constant SrcT* p) {
    return DstVec4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
template <>
inline half4 _kl_qmm_load4<half4, bfloat16_t>(const device bfloat16_t* p) {
    return half4(*(reinterpret_cast<const device bfloat4*>(p)));
}
template <>
inline half4 _kl_qmm_load4<half4, bfloat16_t>(const constant bfloat16_t* p) {
    return half4(*(reinterpret_cast<const constant bfloat4*>(p)));
}
template <>
inline half4 _kl_qmm_load4<half4, half>(const device half* p) {
    return *(reinterpret_cast<const device half4*>(p));
}
template <>
inline half4 _kl_qmm_load4<half4, half>(const constant half* p) {
    return *(reinterpret_cast<const constant half4*>(p));
}
template <>
inline float4 _kl_qmm_load4<float4, bfloat16_t>(const device bfloat16_t* p) {
    return float4(*(reinterpret_cast<const device bfloat4*>(p)));
}
template <>
inline float4 _kl_qmm_load4<float4, bfloat16_t>(const constant bfloat16_t* p) {
    return float4(*(reinterpret_cast<const constant bfloat4*>(p)));
}
template <>
inline float4 _kl_qmm_load4<float4, half>(const device half* p) {
    return float4(*(reinterpret_cast<const device half4*>(p)));
}
template <>
inline float4 _kl_qmm_load4<float4, half>(const constant half* p) {
    return float4(*(reinterpret_cast<const constant half4*>(p)));
}
template <>
inline float4 _kl_qmm_load4<float4, float>(const device float* p) {
    return *(reinterpret_cast<const device float4*>(p));
}
template <>
inline float4 _kl_qmm_load4<float4, float>(const constant float* p) {
    return *(reinterpret_cast<const constant float4*>(p));
}

inline void _kl_dequant_u32_t(uint w, half sc, half bi, threadgroup half* dst, uint ld) {
    ushort2 w16 = as_type<ushort2>(w);
    ushort lo = w16.x;
    ushort hi = w16.y;
    half4 q0 = metal::fma(half4(lo & 0xFu, (lo >> 4) & 0xFu, (lo >> 8) & 0xFu, lo >> 12), sc, bi);
    half4 q1 = metal::fma(half4(hi & 0xFu, (hi >> 4) & 0xFu, (hi >> 8) & 0xFu, hi >> 12), sc, bi);
    dst[0u * ld] = q0.x; dst[1u * ld] = q0.y; dst[2u * ld] = q0.z; dst[3u * ld] = q0.w;
    dst[4u * ld] = q1.x; dst[5u * ld] = q1.y; dst[6u * ld] = q1.z; dst[7u * ld] = q1.w;
}

inline void _kl_dequant_u32_t(uint w, float sc, float bi, threadgroup float* dst, uint ld) {
    ushort2 w16 = as_type<ushort2>(w);
    ushort lo = w16.x;
    ushort hi = w16.y;
    float4 q0 = metal::fma(float4(lo & 0xFu, (lo >> 4) & 0xFu, (lo >> 8) & 0xFu, lo >> 12), sc, bi);
    float4 q1 = metal::fma(float4(hi & 0xFu, (hi >> 4) & 0xFu, (hi >> 8) & 0xFu, hi >> 12), sc, bi);
    dst[0u * ld] = q0.x; dst[1u * ld] = q0.y; dst[2u * ld] = q0.z; dst[3u * ld] = q0.w;
    dst[4u * ld] = q1.x; dst[5u * ld] = q1.y; dst[6u * ld] = q1.z; dst[7u * ld] = q1.w;
}
"""


@dataclass(frozen=True)
class QmmTuneConfig:
    """Apple7 tuning configuration for 4-bit affine quantized matmul (MLX format)."""

    bm: int = 64
    bn: int = 64
    bk: int = 32
    wm: int = 2
    wn: int = 2
    pad_a: int = 8
    pad_b: int = 8
    swizzle: int = 4
    vec_w: int = 2
    prefetch: bool = True
    tg_dtype: str = "half"  # "half" (fast Apple7 simdgroup_half8x8 -> fp32 acc) | "float"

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

    def sram_bytes(self, runtime_dtype: str = "bf16") -> int:
        bpe = 4 if (self.tg_dtype == "float" or runtime_dtype.lower() in ("fp32", "f32", "float32")) else 2
        sa_elems = self.bm * (self.bk + self.pad_a)
        sb_elems = self.bk * (self.bn + self.pad_b)
        tile_bytes = (sa_elems + sb_elems) * bpe
        epi_bytes = self.num_simdgroups * 64 * 4
        raw = max(tile_bytes, epi_bytes)
        return ((raw + 15) // 16) * 16

    def fits_apple7_sram(self, runtime_dtype: str = "bf16") -> bool:
        return self.sram_bytes(runtime_dtype) <= APPLE7_MAX_SHARED_BYTES

    def validate(self, runtime_dtype: str | None = None) -> None:
        for name, val in (("bm", self.bm), ("bn", self.bn), ("bk", self.bk)):
            if val < 8 or val % 8 != 0:
                raise ValueError(f"{name} must be a positive multiple of 8, got {val}")
        if self.wm < 1 or self.wn < 1:
            raise ValueError(f"wm and wn must be >= 1, got ({self.wm}, {self.wn})")
        if self.tg_size > 1024:
            raise ValueError(f"Threadgroup size {self.tg_size} exceeds Apple7 max 1024")
        if self.bm % (self.wm * 8) != 0 or self.bn % (self.wn * 8) != 0:
            raise ValueError(f"Tile ({self.bm}, {self.bn}) not divisible by ({self.wm * 8}, {self.wn * 8})")
        if self.vec_w not in (1, 2, 4) or (self.bk // 8) % self.vec_w != 0:
            raise ValueError(f"vec_w={self.vec_w} must divide bk/8={self.bk // 8}")
        if self.tg_dtype not in ("half", "float"):
            raise ValueError(f"tg_dtype must be 'half' or 'float', got {self.tg_dtype!r}")
        if self.swizzle < 1:
            raise ValueError(f"swizzle must be >= 1, got {self.swizzle}")
        if runtime_dtype is not None and not self.fits_apple7_sram(runtime_dtype):
            raise ValueError(
                f"QmmTuneConfig {self} requires {self.sram_bytes(runtime_dtype)}B TG SRAM "
                f"exceeding Apple7 32 KB limit ({APPLE7_MAX_SHARED_BYTES}B)"
            )

    def label(self) -> str:
        pf = "pf1" if self.prefetch else "pf0"
        return f"{self.bm}x{self.bn}x{self.bk}_sg{self.wm}x{self.wn}_sw{self.swizzle}_vw{self.vec_w}_{pf}_{self.tg_dtype}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "bm": self.bm,
            "bn": self.bn,
            "bk": self.bk,
            "wm": self.wm,
            "wn": self.wn,
            "pad_a": self.pad_a,
            "pad_b": self.pad_b,
            "swizzle": self.swizzle,
            "vec_w": self.vec_w,
            "prefetch": self.prefetch,
            "tg_dtype": self.tg_dtype,
            "tg_size": self.tg_size,
            "sram_bytes_bf16": self.sram_bytes("bf16"),
            "sram_bytes_fp32": self.sram_bytes("fp32"),
        }


DEFAULT_QMM_TUNE_CONFIG = QmmTuneConfig(
    bm=64,
    bn=64,
    bk=32,
    wm=2,
    wn=2,
    pad_a=8,
    pad_b=8,
    swizzle=4,
    vec_w=2,
    prefetch=True,
    tg_dtype="half",
)


def build_qmm_search_space(runtime_dtype: str = "bf16") -> list[QmmTuneConfig]:
    """Curated Apple7 32 KB SRAM-validated search space for 4-bit affine QMM."""
    candidates = [
        DEFAULT_QMM_TUNE_CONFIG,
        QmmTuneConfig(bm=64, bn=64, bk=32, wm=2, wn=2, swizzle=4, vec_w=2, prefetch=False, tg_dtype="half"),
        QmmTuneConfig(bm=64, bn=64, bk=32, wm=2, wn=2, swizzle=8, vec_w=2, prefetch=True, tg_dtype="half"),
        QmmTuneConfig(bm=64, bn=64, bk=32, wm=2, wn=2, swizzle=1, vec_w=2, prefetch=True, tg_dtype="half"),
        QmmTuneConfig(bm=64, bn=64, bk=32, wm=2, wn=2, swizzle=4, vec_w=1, prefetch=True, tg_dtype="half"),
        QmmTuneConfig(bm=64, bn=128, bk=32, wm=2, wn=4, swizzle=4, vec_w=2, prefetch=False, tg_dtype="half"),
        QmmTuneConfig(bm=64, bn=128, bk=32, wm=2, wn=4, swizzle=4, vec_w=2, prefetch=True, tg_dtype="half"),
        QmmTuneConfig(bm=128, bn=64, bk=32, wm=4, wn=2, swizzle=4, vec_w=2, prefetch=True, tg_dtype="half"),
        QmmTuneConfig(bm=128, bn=64, bk=32, wm=4, wn=2, swizzle=4, vec_w=1, prefetch=True, tg_dtype="half"),
        QmmTuneConfig(bm=64, bn=64, bk=16, wm=2, wn=2, swizzle=4, vec_w=1, prefetch=True, tg_dtype="half"),
        QmmTuneConfig(bm=64, bn=64, bk=32, wm=4, wn=2, swizzle=4, vec_w=1, prefetch=False, tg_dtype="float"),
    ]
    out: list[QmmTuneConfig] = []
    seen: set[QmmTuneConfig] = set()
    for cfg in candidates:
        if cfg.fits_apple7_sram(runtime_dtype) and cfg not in seen:
            out.append(cfg)
            seen.add(cfg)
    return out


def _pick_vec_a(bm: int, bk: int, tg: int) -> int:
    for va in (8, 4):
        if bk % va == 0 and (bm * bk) % (tg * va) == 0:
            return va
    return 4


def emit_qmm_kernel(
    emitter: Any,
    p_stmt: ParallelStmt,
    qmm_cfg: QmmTuneConfig,
) -> tuple[str, str]:
    """Emit (header, body_source) for an Apple7 4-bit affine quantized matmul kernel."""
    qmm_cfg.validate()
    qm = emitter.ir.qmm_meta or {}
    in_bufs = [b["name"] for b in emitter.ir.buffers if b["access"] in ("read", "read_write")]
    out_bufs = [b["name"] for b in emitter.ir.buffers if b["access"] == "write"]
    if len(in_bufs) < 4 or len(out_bufs) < 1:
        raise ValueError(f"QMM kernel '{emitter.ir.name}' requires (x, w_packed, scales, biases) inputs and >= 1 output")

    w_buf = str(qm.get("w_packed", in_bufs[1]))
    s_buf = str(qm.get("scales", in_bufs[2]))
    b_buf = str(qm.get("biases", in_bufs[3]))
    x_buf = next((n for n in in_bufs if n not in (w_buf, s_buf, b_buf)), in_bufs[0])
    y_buf = out_bufs[0]
    group_size = int(qm.get("group_size", 64))

    BM, BN, BK = qmm_cfg.bm, qmm_cfg.bn, qmm_cfg.bk
    WM, WN = qmm_cfg.wm, qmm_cfg.wn
    TM, TN = qmm_cfg.tm, qmm_cfg.tn
    tg = qmm_cfg.tg_size
    vw = qmm_cfg.vec_w
    va = _pick_vec_a(BM, BK, tg)

    x_mt = emitter._metal_type(emitter.buffers[x_buf]["generic_dtype"])
    y_mt = emitter._metal_type(emitter.buffers[y_buf]["generic_dtype"])
    force_fp32_tg = "true" if qmm_cfg.tg_dtype == "float" else "false"

    a_row_vecs = BK // va
    a_iters = (BM * BK) // (tg * va)

    b_row_words = BK // 8
    b_row_groups = b_row_words // vw
    b_total_groups = BN * b_row_groups
    b_iters = max(1, (b_total_groups + tg - 1) // tg)
    b_exact = (b_total_groups % tg == 0)
    w_vec_t = {1: "uint", 2: "uint2", 4: "uint4"}[vw]

    # Fast-path load/store snippets for aligned interior tiles
    load_a_reg: list[str] = []
    store_a_reg: list[str] = []
    for k in range(a_iters):
        idx = f"(tid + {k * tg}u)" if k > 0 else "tid"
        load_a_reg.append(f"            const uint _ar{k} = {idx} / {a_row_vecs}u;")
        load_a_reg.append(f"            const uint _ac{k} = ({idx} % {a_row_vecs}u) * {va}u;")
        if va == 8:
            load_a_reg.append(f"            const _vec4_t _av{k}a = _kl_qmm_load4<_vec4_t>({x_buf} + (bm + _ar{k}) * _K + (_kt + _ac{k}));")
            load_a_reg.append(f"            const _vec4_t _av{k}b = _kl_qmm_load4<_vec4_t>({x_buf} + (bm + _ar{k}) * _K + (_kt + _ac{k} + 4u));")
            store_a_reg.append(f"            *(reinterpret_cast<threadgroup _vec4_t*>(&Sa[_ar{k} * _SA_LD + _ac{k}])) = _av{k}a;")
            store_a_reg.append(f"            *(reinterpret_cast<threadgroup _vec4_t*>(&Sa[_ar{k} * _SA_LD + _ac{k} + 4u])) = _av{k}b;")
        else:
            load_a_reg.append(f"            const _vec4_t _av{k}a = _kl_qmm_load4<_vec4_t>({x_buf} + (bm + _ar{k}) * _K + (_kt + _ac{k}));")
            store_a_reg.append(f"            *(reinterpret_cast<threadgroup _vec4_t*>(&Sa[_ar{k} * _SA_LD + _ac{k}])) = _av{k}a;")

    same_group_per_tile = (BK <= group_size)
    load_b_reg: list[str] = []
    store_b_reg: list[str] = []
    for k in range(b_iters):
        idx = f"(tid + {k * tg}u)" if k > 0 else "tid"
        guard = "" if b_exact else f"if ({idx} < {b_total_groups}u) "
        load_b_reg.append(f"            {w_vec_t} _wv{k} = {w_vec_t}(0u); _tg_t _sc{k} = static_cast<_tg_t>(0.0f); _tg_t _bi{k} = static_cast<_tg_t>(0.0f); uint _br{k} = 0u; uint _bcw{k} = 0u;")
        load_b_reg.append(f"            {guard}{{")
        load_b_reg.append(f"                _br{k} = {idx} / {b_row_groups}u;")
        load_b_reg.append(f"                _bcw{k} = ({idx} % {b_row_groups}u) * {vw}u;")
        load_b_reg.append(f"                const uint _gn = bn + _br{k};")
        load_b_reg.append(f"                _wv{k} = *(reinterpret_cast<const device {w_vec_t}*>({w_buf} + _gn * _K_packed + (_kt >> 3) + _bcw{k}));")
        g_expr = f"(_kt / {group_size}u)" if same_group_per_tile else f"((_kt + (_bcw{k} << 3)) / {group_size}u)"
        load_b_reg.append(f"                const uint _g = {g_expr};")
        load_b_reg.append(f"                _sc{k} = static_cast<_tg_t>({s_buf}[_gn * _K_groups + _g]);")
        load_b_reg.append(f"                _bi{k} = static_cast<_tg_t>({b_buf}[_gn * _K_groups + _g]);")
        load_b_reg.append("            }")

        store_b_reg.append(f"            {guard}{{")
        for vi in range(vw):
            comp = "" if vw == 1 else f".{'xyzw'[vi]}"
            store_b_reg.append(
                f"                _kl_dequant_u32_t(_wv{k}{comp}, _sc{k}, _bi{k}, &Sb[((_bcw{k} + {vi}u) << 3) * _SB_LD + _br{k}], _SB_LD);"
            )
        store_b_reg.append("            }")

    compute_lines: list[str] = [
        "            #pragma unroll",
        f"            for (uint _kk = 0u; _kk < {BK}u; _kk += 8u) {{",
        f"                metal::simdgroup_matrix<_tg_t, 8, 8> _fa[{TM}];",
        f"                metal::simdgroup_matrix<_tg_t, 8, 8> _fb[{TN}];",
        "                #pragma unroll",
        f"                for (uint _i = 0u; _i < {TM}u; ++_i) {{",
        "                    metal::simdgroup_load(_fa[_i], &Sa[(sg_m + _i * 8u) * _SA_LD + _kk], _SA_LD, ulong2(0, 0), false);",
        "                }",
        "                #pragma unroll",
        f"                for (uint _j = 0u; _j < {TN}u; ++_j) {{",
        "                    metal::simdgroup_load(_fb[_j], &Sb[_kk * _SB_LD + (sg_n + _j * 8u)], _SB_LD, ulong2(0, 0), false);",
        "                }",
        "                #pragma unroll",
        f"                for (uint _i = 0u; _i < {TM}u; ++_i) {{",
        "                    #pragma unroll",
        f"                    for (uint _j = 0u; _j < {TN}u; ++_j) {{",
        "                        metal::simdgroup_multiply_accumulate(acc[_i][_j], _fa[_i], _fb[_j], acc[_i][_j]);",
        "                    }",
        "                }",
        "            }",
    ]

    lines: list[str] = []
    lines.extend(emitter._emit_dim_and_scalar_prolog())
    lines.append(f"const uint _M = uint({x_buf}_shape[0]);")
    lines.append(f"const uint _K = uint({x_buf}_shape[1]);")
    lines.append(f"const uint _N = uint({w_buf}_shape[0]);")
    lines.append(f"const uint _K_packed = uint({w_buf}_shape[1]);")
    lines.append(f"const uint _K_groups = uint({s_buf}_shape[1]);")
    lines.append(f"using _Traits = _KlQmmTraits<{x_mt}, {force_fp32_tg}>;")
    lines.append("using _tg_t = typename _Traits::tg_t;")
    lines.append("using _vec4_t = typename _Traits::vec4_t;")
    lines.append(f"constexpr uint _SA_LD = {BK + qmm_cfg.pad_a}u;")
    lines.append(f"constexpr uint _SB_LD = {BN + qmm_cfg.pad_b}u;")
    lines.append(f"constexpr uint _SA_STRIDE = {BM}u * _SA_LD;")
    lines.append(f"constexpr uint _SB_STRIDE = {BK}u * _SB_LD;")
    lines.append("constexpr uint _TILE_BYTES = (_SA_STRIDE + _SB_STRIDE) * sizeof(_tg_t);")
    lines.append(f"constexpr uint _EPI_BYTES = {WM * WN * 64}u * sizeof(float);")
    lines.append("constexpr uint _RAW_BYTES = (_TILE_BYTES > _EPI_BYTES) ? _TILE_BYTES : _EPI_BYTES;")
    lines.append("threadgroup ulong2 _tg_raw[(_RAW_BYTES + 15u) / 16u];")
    lines.append("")
    lines.append("const uint tid = thread_position_in_threadgroup.x;")

    if qmm_cfg.swizzle > 1:
        sw = qmm_cfg.swizzle
        lines.append("const uint _nx = threadgroups_per_grid.x;")
        lines.append("const uint _ny = threadgroups_per_grid.y;")
        lines.append("const uint _lin = threadgroup_position_in_grid.y * _nx + threadgroup_position_in_grid.x;")
        lines.append(f"constexpr uint _sw = {sw}u;")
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
    lines.append("threadgroup _tg_t* Sb = Sa + _SA_STRIDE;")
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

    # Fast interior path vs exact OOB-masked edge/odd path
    lines.append(f"const bool _fast_k = (bm + {BM}u <= _M) && (bn + {BN}u <= _N) && ((_K % {BK}u) == 0u) && ((_K & 7u) == 0u) && (_K > 0u);")
    lines.append("if (_fast_k) {")
    if qmm_cfg.prefetch:
        lines.append("    {")
        lines.append("        const uint _kt = 0u;")
        lines.extend(load_a_reg)
        lines.extend(load_b_reg)
        lines.extend(store_a_reg)
        lines.extend(store_b_reg)
        lines.append("    }")
        lines.append("    threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
        lines.append(f"    for (uint _kt = {BK}u; _kt < _K; _kt += {BK}u) {{")
        lines.extend(load_a_reg)
        lines.extend(load_b_reg)
        lines.extend(compute_lines)
        lines.append("        threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
        lines.extend(store_a_reg)
        lines.extend(store_b_reg)
        lines.append("        threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
        lines.append("    }")
        lines.extend(compute_lines)
    else:
        lines.append(f"    for (uint _kt = 0u; _kt < _K; _kt += {BK}u) {{")
        lines.extend(load_a_reg)
        lines.extend(load_b_reg)
        lines.extend(store_a_reg)
        lines.extend(store_b_reg)
        lines.append("        threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
        lines.extend(compute_lines)
        lines.append("        threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
        lines.append("    }")
    lines.append("} else {")
    lines.append(f"    for (uint _kt = 0u; _kt < _K; _kt += {BK}u) {{")
    lines.append(f"        for (uint _idx = tid; _idx < {BM * BK}u; _idx += {tg}u) {{")
    lines.append(f"            const uint _r = _idx / {BK}u;")
    lines.append(f"            const uint _c = _idx % {BK}u;")
    lines.append("            const uint _gr = bm + _r;")
    lines.append("            const uint _gc = _kt + _c;")
    lines.append(f"            Sa[_r * _SA_LD + _c] = (_gr < _M && _gc < _K) ? static_cast<_tg_t>({x_buf}[_gr * _K + _gc]) : static_cast<_tg_t>(0.0f);")
    lines.append("        }")
    lines.append(f"        for (uint _idx = tid; _idx < {BN * BK}u; _idx += {tg}u) {{")
    lines.append(f"            const uint _r = _idx / {BK}u;")
    lines.append(f"            const uint _c = _idx % {BK}u;")
    lines.append("            const uint _gn = bn + _r;")
    lines.append("            const uint _gk = _kt + _c;")
    lines.append("            _tg_t _val = static_cast<_tg_t>(0.0f);")
    lines.append("            if (_gn < _N && _gk < _K) {")
    lines.append(f"                const uint _w = {w_buf}[_gn * _K_packed + (_gk >> 3)];")
    lines.append("                const uint _q = (_w >> ((_gk & 7u) * 4u)) & 0xFu;")
    lines.append(f"                const uint _g = _gk / {group_size}u;")
    lines.append(f"                const float _sc = static_cast<float>({s_buf}[_gn * _K_groups + _g]);")
    lines.append(f"                const float _bi = static_cast<float>({b_buf}[_gn * _K_groups + _g]);")
    lines.append("                _val = static_cast<_tg_t>(metal::fma(static_cast<float>(_q), _sc, _bi));")
    lines.append("            }")
    lines.append("            Sb[_c * _SB_LD + _r] = _val;")
    lines.append("        }")
    lines.append("        threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
    lines.extend(compute_lines)
    lines.append("        threadgroup_barrier(metal::mem_flags::mem_threadgroup);")
    lines.append("    }")
    lines.append("}")

    # Bounds-safe epilogue reusing _tg_raw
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
    lines.append("        if (_gr0 + 8u <= _M && _gc0 + 8u <= _N) {")
    lines.append("            const uint _r0 = _lane / 8u;")
    lines.append("            const uint _c0 = _lane % 8u;")
    lines.append(f"            {y_buf}[(_gr0 + _r0) * _N + (_gc0 + _c0)] = static_cast<{y_mt}>(_sc[sid * 64u + _lane]);")
    lines.append(f"            {y_buf}[(_gr0 + _r0 + 4u) * _N + (_gc0 + _c0)] = static_cast<{y_mt}>(_sc[sid * 64u + _lane + 32u]);")
    lines.append("        } else {")
    lines.append("            for (uint _e = _lane; _e < 64u; _e += 32u) {")
    lines.append("                const uint _gr = _gr0 + (_e / 8u);")
    lines.append("                const uint _gc = _gc0 + (_e % 8u);")
    lines.append("                if (_gr < _M && _gc < _N) {")
    lines.append(f"                    {y_buf}[_gr * _N + _gc] = static_cast<{y_mt}>(_sc[sid * 64u + _e]);")
    lines.append("                }")
    lines.append("            }")
    lines.append("        }")
    lines.append("        simdgroup_barrier(metal::mem_flags::mem_threadgroup);")
    lines.append("    }")
    lines.append("}")

    return QMM_METAL_HEADER, "\n".join(lines) + "\n"


def resolve_qmm_grid_and_tg(
    M: int,
    N: int,
    qmm_cfg: QmmTuneConfig,
    runtime_dtype: str = "bf16",
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Compute concrete (grid, threadgroup) for a 4-bit affine QMM kernel and enforce 32 KB SRAM."""
    qmm_cfg.validate(runtime_dtype)
    tg_x = qmm_cfg.tg_size
    tiles_n = max(1, (N + qmm_cfg.bn - 1) // qmm_cfg.bn)
    tiles_m = max(1, (M + qmm_cfg.bm - 1) // qmm_cfg.bm)
    return (tiles_n * tg_x, tiles_m, 1), (tg_x, 1, 1)


__all__ = [
    "DEFAULT_QMM_TUNE_CONFIG",
    "QMM_METAL_HEADER",
    "QmmTuneConfig",
    "build_qmm_search_space",
    "emit_qmm_kernel",
    "resolve_qmm_grid_and_tg",
]
