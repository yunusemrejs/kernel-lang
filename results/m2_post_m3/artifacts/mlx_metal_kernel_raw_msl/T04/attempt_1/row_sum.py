import mlx.core as mx

_SRC = r"""
    const uint N = uint(x_shape[x_ndim - 1]);
    uint total = 1u;
    for (int d = 0; d < x_ndim; ++d) { total *= uint(x_shape[d]); }
    const uint batch = (N == 0u) ? 0u : total / N;
    const uint row = threadgroup_position_in_grid.x;
    if (row >= batch) return;
    const uint tid = thread_position_in_threadgroup.x;
    const uint tpg = threads_per_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sid = simdgroup_index_in_threadgroup;
    const uint num_simds = (tpg + 31u) / 32u;
    threadgroup float scratch[32];

    const uint base = row * N;
    float acc = 0.0f;
    for (uint c = tid; c < N; c += tpg) {
        acc += static_cast<float>(x[base + c]);
    }
    acc = metal::simd_sum(acc);
    if (num_simds > 1u) {
        if (lane == 0u) scratch[sid] = acc;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sid == 0u) {
            float v = metal::simd_sum((lane < num_simds) ? scratch[lane] : 0.0f);
            if (lane == 0u) scratch[0] = v;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        acc = scratch[0];
    }
    if (tid == 0u) {
        out[row] = static_cast<T>(acc);
    }
"""


def build_kernel():
    return mx.fast.metal_kernel(
        name="row_sum_k",
        input_names=["x"],
        output_names=["out"],
        source=_SRC,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, *inputs, **scalars):
    x = inputs[0]
    N = x.shape[-1]
    batch = 1
    for d in x.shape[:-1]:
        batch *= d
    if N >= 1024:
        tg = 256
    elif N >= 256:
        tg = 128
    else:
        tg = 32
    outs = kernel(
        inputs=[x],
        template=[("T", x.dtype)],
        grid=(batch * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[tuple(x.shape[:-1])],
        output_dtypes=[x.dtype],
    )
    return outs[0]
