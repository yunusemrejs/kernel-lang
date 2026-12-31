import mlx.core as mx

_SOURCE = r"""
    const uint M = uint(x_shape[0]);
    const uint N = uint(x_shape[1]);
    const uint row = threadgroup_position_in_grid.x;
    if (row >= M) return;
    const uint tid = thread_position_in_threadgroup.x;
    const uint tpg = threads_per_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sid = simdgroup_index_in_threadgroup;

    threadgroup float scratch[32];

    const uint base = row * N;
    float acc = -INFINITY;
    for (uint c = tid; c < N; c += tpg) {
        acc = metal::max(acc, static_cast<float>(x[base + c]));
    }
    acc = metal::simd_max(acc);

    const uint num_simds = (tpg + 31u) / 32u;
    if (num_simds > 1u) {
        if (lane == 0u) scratch[sid] = acc;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sid == 0u) {
            float v = (lane < num_simds) ? scratch[lane] : -INFINITY;
            v = metal::simd_max(v);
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
        name="row_max_kernel",
        input_names=["x"],
        output_names=["out"],
        source=_SOURCE,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, *inputs, **scalars):
    x = inputs[0]
    M, N = x.shape
    tg = 256
    if N <= 32:
        tg = 32
    elif N <= 128:
        tg = 128
    outs = kernel(
        inputs=[x],
        template=[("T", x.dtype)],
        grid=(M * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(M,)],
        output_dtypes=[x.dtype],
    )
    return outs[0]
