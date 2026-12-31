import mlx.core as mx

_HEADER = r"""
inline float tg_red(float v, bool is_max, threadgroup float* scratch,
                    uint lane, uint sid, uint num_simds) {
    v = is_max ? metal::simd_max(v) : metal::simd_sum(v);
    if (num_simds > 1u) {
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (lane == 0u) scratch[sid] = v;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        float p = (lane < num_simds) ? scratch[lane] : (is_max ? -INFINITY : 0.0f);
        v = is_max ? metal::simd_max(p) : metal::simd_sum(p);
    }
    return v;
}
"""

_SOURCE = r"""
const uint N = uint(x_shape[x_ndim - 1]);
uint batch = 1u;
for (int d = 0; d < x_ndim - 1; ++d) { batch *= uint(x_shape[d]); }
const uint row = threadgroup_position_in_grid.x;
if (row >= batch) return;
const uint tid = thread_position_in_threadgroup.x;
const uint tpg = threads_per_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sid = simdgroup_index_in_threadgroup;
const uint num_simds = (tpg + 31u) / 32u;
const uint base = row * N;
threadgroup float scratch[32];

constexpr uint VEC = 16u / sizeof(T);
constexpr uint R = 2u;

if ((N % VEC) == 0u) {
    const uint NV = N / VEC;
    const device uint4* xv = reinterpret_cast<const device uint4*>(x + base);
    device uint4* ov = reinterpret_cast<device uint4*>(out + base);
    float f[R][VEC];
    float rmax = -INFINITY;
    for (uint i = 0u; i < R; ++i) {
        uint c = tid + i * tpg;
        if (c < NV) {
            uint4 raw = xv[c];
            T t[VEC];
            *reinterpret_cast<thread uint4*>(t) = raw;
            for (uint k = 0u; k < VEC; ++k) {
                float a = static_cast<float>(t[k]);
                f[i][k] = a;
                rmax = metal::max(rmax, a);
            }
        } else {
            for (uint k = 0u; k < VEC; ++k) { f[i][k] = -INFINITY; }
        }
    }
    for (uint c = tid + R * tpg; c < NV; c += tpg) {
        uint4 raw = xv[c];
        T t[VEC];
        *reinterpret_cast<thread uint4*>(t) = raw;
        for (uint k = 0u; k < VEC; ++k) { rmax = metal::max(rmax, static_cast<float>(t[k])); }
    }
    rmax = tg_red(rmax, true, scratch, lane, sid, num_simds);

    float rsum = 0.0f;
    for (uint i = 0u; i < R; ++i) {
        for (uint k = 0u; k < VEC; ++k) {
            float e = metal::exp(f[i][k] - rmax);
            f[i][k] = e;
            rsum += e;
        }
    }
    for (uint c = tid + R * tpg; c < NV; c += tpg) {
        uint4 raw = xv[c];
        T t[VEC];
        *reinterpret_cast<thread uint4*>(t) = raw;
        for (uint k = 0u; k < VEC; ++k) { rsum += metal::exp(static_cast<float>(t[k]) - rmax); }
    }
    rsum = tg_red(rsum, false, scratch, lane, sid, num_simds);
    const float inv_s = 1.0f / rsum;

    for (uint i = 0u; i < R; ++i) {
        uint c = tid + i * tpg;
        if (c < NV) {
            T t[VEC];
            for (uint k = 0u; k < VEC; ++k) { t[k] = static_cast<T>(f[i][k] * inv_s); }
            ov[c] = *reinterpret_cast<thread uint4*>(t);
        }
    }
    for (uint c = tid + R * tpg; c < NV; c += tpg) {
        uint4 raw = xv[c];
        T t[VEC];
        *reinterpret_cast<thread uint4*>(t) = raw;
        T o[VEC];
        for (uint k = 0u; k < VEC; ++k) {
            o[k] = static_cast<T>(metal::exp(static_cast<float>(t[k]) - rmax) * inv_s);
        }
        ov[c] = *reinterpret_cast<thread uint4*>(o);
    }
} else {
    float rmax = -INFINITY;
    for (uint c = tid; c < N; c += tpg) { rmax = metal::max(rmax, static_cast<float>(x[base + c])); }
    rmax = tg_red(rmax, true, scratch, lane, sid, num_simds);
    float rsum = 0.0f;
    for (uint c = tid; c < N; c += tpg) { rsum += metal::exp(static_cast<float>(x[base + c]) - rmax); }
    rsum = tg_red(rsum, false, scratch, lane, sid, num_simds);
    const float inv_s = 1.0f / rsum;
    for (uint c = tid; c < N; c += tpg) {
        out[base + c] = static_cast<T>(metal::exp(static_cast<float>(x[base + c]) - rmax) * inv_s);
    }
}
"""


def build_kernel():
    return mx.fast.metal_kernel(
        name="softmax_last_axis_t07_v3",
        input_names=["x"],
        output_names=["out"],
        source=_SOURCE,
        header=_HEADER,
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, *inputs, **scalars):
    x = inputs[0]
    N = x.shape[-1]
    batch = 1
    for s in x.shape[:-1]:
        batch *= s
    vec = 16 // x.dtype.size
    if N % vec == 0:
        nv = N // vec
        tg = ((nv + 1) // 2 + 31) // 32 * 32
    else:
        tg = (min(N, 256) + 31) // 32 * 32
    tg = max(32, min(1024, tg))
    outs = kernel(
        inputs=[x],
        template=[("T", x.dtype)],
        grid=(batch * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return outs[0]
