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

    threadgroup float scratch[32];
    threadgroup float bcast;

    const uint base = row * N;
    float acc = 0.0f;
    for (uint c = tid; c < N; c += tpg) {
        float v = static_cast<float>(x[base + c]);
        acc = metal::fma(v, v, acc);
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
    if (tid == 0u) {
        out[row] = static_cast<T>(metal::sqrt(acc + eps[0]));
    }
"""


def build_kernel():
    return mx.fast.metal_kernel(
        name="row_l2_norm",
        input_names=["x", "eps"],
        output_names=["out"],
        source=_SOURCE,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, x, eps=1e-6, **kwargs):
    N = x.shape[-1]
    batch = 1
    for d in x.shape[:-1]:
        batch *= d
    if N >= 1024:
        tg = 256
    elif N >= 256:
        tg = 128
    elif N >= 64:
        tg = 64
    else:
        tg = 32
    eps_arr = mx.array([float(eps)], dtype=mx.float32)
    out = kernel(
        inputs=[x, eps_arr],
        template=[("T", x.dtype)],
        grid=(batch * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape[:-1]],
        output_dtypes=[x.dtype],
    )
    return out[0]
