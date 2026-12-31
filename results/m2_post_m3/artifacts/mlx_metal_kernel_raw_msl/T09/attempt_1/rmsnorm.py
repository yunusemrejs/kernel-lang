import mlx.core as mx

_SRC = r"""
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

threadgroup float scratch[32];
threadgroup float bcast;

const uint base = row * D;
float acc = 0.0f;
for (uint c = tid; c < D; c += tpg) {
    float v = static_cast<float>(x[base + c]);
    acc += v * v;
}
acc = metal::simd_sum(acc);
if (num_simds > 1u) {
    if (lane == 0u) scratch[sid] = acc;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sid == 0u) {
        float v = metal::simd_sum((lane < num_simds) ? scratch[lane] : 0.0f);
        if (lane == 0u) bcast = v;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    acc = bcast;
}
const float inv_rms = metal::rsqrt(acc / static_cast<float>(D) + eps[0]);
for (uint c = tid; c < D; c += tpg) {
    float v = static_cast<float>(x[base + c]);
    float w = static_cast<float>(weight[c]);
    out[base + c] = static_cast<T>(v * inv_rms * w);
}
"""


def build_kernel():
    return mx.fast.metal_kernel(
        name="rmsnorm_rows",
        input_names=["x", "weight", "eps"],
        output_names=["out"],
        source=_SRC,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, x, weight, eps=1e-6, **kwargs):
    D = x.shape[-1]
    batch = 1
    for s in x.shape[:-1]:
        batch *= s
    if D >= 1024:
        tg = 256
    elif D >= 256:
        tg = 128
    else:
        tg = 32
    eps_arr = mx.array([float(eps)], dtype=mx.float32)
    outs = kernel(
        inputs=[x, weight, eps_arr],
        template=[("T", x.dtype)],
        grid=(batch * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return outs[0]
