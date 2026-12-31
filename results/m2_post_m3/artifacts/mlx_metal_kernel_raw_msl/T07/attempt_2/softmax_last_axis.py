import mlx.core as mx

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

threadgroup float scratch_a[32];
threadgroup float scratch_b[32];
threadgroup float bcast_a;
threadgroup float bcast_b;

// Single global read: cache up to 4 elements per thread in registers.
float v[4];
float rmax = -INFINITY;
for (uint i = 0u; i < 4u; ++i) {
    uint c = tid + i * tpg;
    float t = -INFINITY;
    if (c < N) { t = static_cast<float>(x[base + c]); }
    v[i] = t;
    rmax = metal::max(rmax, t);
}
// Tail for rows longer than 4*tpg (re-read later).
for (uint c = tid + 4u * tpg; c < N; c += tpg) {
    rmax = metal::max(rmax, static_cast<float>(x[base + c]));
}
rmax = metal::simd_max(rmax);
if (num_simds > 1u) {
    if (lane == 0u) scratch_a[sid] = rmax;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sid == 0u) {
        float m = metal::simd_max((lane < num_simds) ? scratch_a[lane] : -INFINITY);
        if (lane == 0u) bcast_a = m;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    rmax = bcast_a;
}

float rsum = 0.0f;
for (uint i = 0u; i < 4u; ++i) {
    float e = metal::exp(v[i] - rmax);
    v[i] = e;
    rsum += e;
}
for (uint c = tid + 4u * tpg; c < N; c += tpg) {
    rsum += metal::exp(static_cast<float>(x[base + c]) - rmax);
}
rsum = metal::simd_sum(rsum);
if (num_simds > 1u) {
    if (lane == 0u) scratch_b[sid] = rsum;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sid == 0u) {
        float s = metal::simd_sum((lane < num_simds) ? scratch_b[lane] : 0.0f);
        if (lane == 0u) bcast_b = s;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    rsum = bcast_b;
}
const float inv_s = 1.0f / rsum;
for (uint i = 0u; i < 4u; ++i) {
    uint c = tid + i * tpg;
    if (c < N) { out[base + c] = static_cast<T>(v[i] * inv_s); }
}
for (uint c = tid + 4u * tpg; c < N; c += tpg) {
    out[base + c] = static_cast<T>(metal::exp(static_cast<float>(x[base + c]) - rmax) * inv_s);
}
"""


def build_kernel():
    return mx.fast.metal_kernel(
        name="softmax_last_axis_t07_v2",
        input_names=["x"],
        output_names=["out"],
        source=_SOURCE,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, *inputs, **scalars):
    x = inputs[0]
    N = x.shape[-1]
    batch = 1
    for s in x.shape[:-1]:
        batch *= s
    tg = ((N + 3) // 4 + 31) // 32 * 32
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
