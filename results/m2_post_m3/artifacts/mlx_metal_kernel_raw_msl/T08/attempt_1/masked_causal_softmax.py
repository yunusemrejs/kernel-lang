import mlx.core as mx

_SOURCE = r"""
const uint S = uint(x_shape[x_ndim - 1]);
const uint row_g = threadgroup_position_in_grid.x;   // flattened (bh * S + i)
const uint i = row_g % S;
const uint tid = thread_position_in_threadgroup.x;
const uint tpg = threads_per_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sid = simdgroup_index_in_threadgroup;
const uint num_simds = (tpg + 31u) / 32u;
const float sc = static_cast<float>(scale[0]);
const uint base = row_g * S;
const uint len = i + 1u;   // valid columns j <= i

threadgroup float scratch[32];
threadgroup float bcast;

float rmax = -INFINITY;
for (uint c = tid; c < len; c += tpg) {
    rmax = metal::max(rmax, static_cast<float>(x[base + c]) * sc);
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
for (uint c = tid; c < len; c += tpg) {
    rsum += metal::exp(static_cast<float>(x[base + c]) * sc - rmax);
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
for (uint c = tid; c < S; c += tpg) {
    float p = 0.0f;
    if (c < len) {
        p = metal::exp(static_cast<float>(x[base + c]) * sc - rmax) * inv_s;
    }
    out[base + c] = static_cast<T>(p);
}
"""


def build_kernel():
    return mx.fast.metal_kernel(
        name="masked_causal_softmax",
        input_names=["x", "scale"],
        output_names=["out"],
        source=_SOURCE,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, *inputs, **scalars):
    x = inputs[0]
    if "scale" in scalars:
        scale = scalars["scale"]
    elif len(inputs) > 1:
        scale = inputs[1]
    else:
        scale = 1.0
    if isinstance(scale, mx.array):
        scale_arr = scale.astype(mx.float32).reshape((1,))
    else:
        scale_arr = mx.array([float(scale)], dtype=mx.float32)
    S = x.shape[-1]
    rows = 1
    for d in x.shape[:-1]:
        rows *= d
    if S <= 32:
        tg = 32
    elif S <= 128:
        tg = 64 if S <= 64 else 128
    elif S <= 512:
        tg = 256
    else:
        tg = 256
    outs = kernel(
        inputs=[x, scale_arr],
        template=[("T", x.dtype)],
        grid=(rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return outs[0]
