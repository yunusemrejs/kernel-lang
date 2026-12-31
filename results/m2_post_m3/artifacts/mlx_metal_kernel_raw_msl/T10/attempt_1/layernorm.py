import mlx.core as mx


_SOURCE = r"""
const uint D = uint(x_shape[x_ndim - 1]);
uint batch = 1u;
for (int d = 0; d < x_ndim - 1; ++d) { batch *= uint(x_shape[d]); }
const uint row = threadgroup_position_in_grid.x;
if (row >= batch) return;
const uint tid = thread_position_in_threadgroup.x;
const uint tpg = threads_per_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sid = simdgroup_index_in_threadgroup;
const uint num_simds = (tpg + 31u) / 32u;
const float epsv = eps[0];
const uint base = row * D;

threadgroup float scratch[32];
threadgroup float bcast;

// Pass 1: mean
float s = 0.0f;
for (uint c = tid; c < D; c += tpg) {
    s += static_cast<float>(x[base + c]);
}
s = metal::simd_sum(s);
if (num_simds > 1u) {
    if (lane == 0u) scratch[sid] = s;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sid == 0u) {
        float v = metal::simd_sum((lane < num_simds) ? scratch[lane] : 0.0f);
        if (lane == 0u) bcast = v;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    s = bcast;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}
const float mean = s / float(D);

// Pass 2: variance (centered, numerically stable)
float v2 = 0.0f;
for (uint c = tid; c < D; c += tpg) {
    float d = static_cast<float>(x[base + c]) - mean;
    v2 += d * d;
}
v2 = metal::simd_sum(v2);
if (num_simds > 1u) {
    if (lane == 0u) scratch[sid] = v2;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sid == 0u) {
        float v = metal::simd_sum((lane < num_simds) ? scratch[lane] : 0.0f);
        if (lane == 0u) bcast = v;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    v2 = bcast;
}
const float inv = metal::rsqrt(v2 / float(D) + epsv);

for (uint c = tid; c < D; c += tpg) {
    float xv = static_cast<float>(x[base + c]);
    float y = (xv - mean) * inv * static_cast<float>(weight[c]) + static_cast<float>(bias[c]);
    out[base + c] = static_cast<T>(y);
}
"""


def build_kernel():
    return mx.fast.metal_kernel(
        name="layernorm_rows",
        input_names=["x", "weight", "bias", "eps"],
        output_names=["out"],
        source=_SOURCE,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, x, weight, bias, eps=1e-5, **kwargs):
    D = x.shape[-1]
    batch = 1
    for s in x.shape[:-1]:
        batch *= s
    # threadgroup size: multiple of 32, capped at 256, sized to row
    tg = 32
    while tg < 256 and tg * 4 < D:
        tg *= 2
    eps_arr = mx.array([float(eps)], dtype=mx.float32)
    outs = kernel(
        inputs=[x, weight, bias, eps_arr],
        template=[("T", x.dtype)],
        grid=(batch * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return outs[0]
