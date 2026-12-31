import mlx.core as mx


def build_kernel():
    source = r"""
    const uint M = uint(x_shape[0]);
    const uint N = uint(x_shape[1]);
    const uint row = threadgroup_position_in_grid.x;
    if (row >= M) return;
    const uint tid = thread_position_in_threadgroup.x;
    const uint tpg = threads_per_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sid = simdgroup_index_in_threadgroup;
    threadgroup float scratch[32];

    float acc = 0.0f;
    const uint base = row * N;
    for (uint c = tid; c < N; c += tpg) {
        acc += static_cast<float>(x[base + c]);
    }
    acc = metal::simd_sum(acc);
    const uint num_simds = (tpg + 31u) / 32u;
    if (num_simds > 1u) {
        if (lane == 0u) scratch[sid] = acc;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sid == 0u) {
            float v = (lane < num_simds) ? scratch[lane] : 0.0f;
            v = metal::simd_sum(v);
            if (lane == 0u) scratch[0] = v;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        acc = scratch[0];
    }
    if (tid == 0u) {
        out[row] = static_cast<T>(acc);
    }
    """
    return mx.fast.metal_kernel(
        name="row_sum_kernel",
        input_names=["x"],
        output_names=["out"],
        source=source,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, *inputs, **scalars):
    x = inputs[0]
    M, N = x.shape[0], x.shape[1]
    tg = 256 if N >= 256 else 32
    outs = kernel(
        inputs=[x],
        template=[("T", x.dtype)],
        grid=(M * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(M,)],
        output_dtypes=[x.dtype],
    )
    return outs[0]
