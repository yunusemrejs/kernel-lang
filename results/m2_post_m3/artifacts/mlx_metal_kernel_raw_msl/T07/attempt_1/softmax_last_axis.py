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

threadgroup float scratch[32];
threadgroup float bcast;

float rmax = -INFINITY;
for (uint c = tid; c < N; c += tpg) {
    rmax = metal::max(rmax, static_cast<float>(x[base + c]));
}
rmax = metal::simd_max(rmax);
if (num_simds > 1u) {
    if (lane == 0u) scratch[sid] = rmax;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sid == 0u) {
        float v = metal::simd_max((lane < num_simds) ? scratch[lane] : -INFINITY);
        if (lane == 0u) bcast = v;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    rmax = bcast;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}

float rsum = 0.0f;
for (uint c = tid; c < N; c += tpg) {
    rsum += metal::exp(static_cast<float>(x[base + c]) - rmax);
}
rsum = metal::simd_sum(rsum);
if (num_simds > 1u) {
    if (lane == 0u) scratch[sid] = rsum;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sid == 0u) {
        float v = metal::simd_sum((lane < num_simds) ? scratch[lane] : 0.0f);
        if (lane == 0u) bcast = v;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    rsum = bcast;
}
const float inv_s = 1.0f / rsum;
for (uint c = tid; c < N; c += tpg) {
    out[base + c] = static_cast<T>(metal::exp(static_cast<float>(x[base + c]) - rmax) * inv_s);
}
"""


def build_kernel():
    return mx.fast.metal_kernel(
        name="softmax_last_axis_t07",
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
    if N >= 1024:
        tg = 256
    elif N >= 256:
        tg = 128
    elif N >= 64:
        tg = 64
    else:
        tg = 32
    outs = kernel(
        inputs=[x],
        template=[("T", x.dtype)],
        grid=(batch * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return outs[0]
