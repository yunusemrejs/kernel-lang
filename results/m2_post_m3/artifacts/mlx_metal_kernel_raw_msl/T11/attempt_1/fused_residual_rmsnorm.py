import mlx.core as mx


def build_kernel():
    source = r"""
    const uint D = uint(x_shape[x_ndim - 1]);
    uint M = 1u;
    for (int d = 0; d < x_ndim - 1; ++d) { M *= uint(x_shape[d]); }
    const uint row = threadgroup_position_in_grid.x;
    if (row >= M) return;
    const uint tid = thread_position_in_threadgroup.x;
    const uint tpg = threads_per_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sid = simdgroup_index_in_threadgroup;
    const uint num_simds = (tpg + 31u) / 32u;
    const uint base = row * D;

    threadgroup float scratch[32];
    threadgroup float bcast;

    // Pass 1: residual add (rounded to T, matching unfused reference), store, accumulate sum of squares.
    float acc = 0.0f;
    for (uint c = tid; c < D; c += tpg) {
        T r = static_cast<T>(static_cast<float>(x[base + c]) + static_cast<float>(residual[base + c]));
        updated_residual[base + c] = r;
        float v = static_cast<float>(r);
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
    const float inv = metal::rsqrt(acc / float(D) + eps[0]);

    // Pass 2: re-read the same thread's own writes (no barrier needed), normalize.
    for (uint c = tid; c < D; c += tpg) {
        float v = static_cast<float>(updated_residual[base + c]);
        out_normed[base + c] = static_cast<T>(v * inv * static_cast<float>(weight[c]));
    }
    """
    return mx.fast.metal_kernel(
        name="fused_residual_rmsnorm",
        input_names=["x", "residual", "weight", "eps"],
        output_names=["out_normed", "updated_residual"],
        source=source,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, x, residual, weight, eps=1e-6, **kwargs):
    shape = x.shape
    D = shape[-1]
    M = 1
    for s in shape[:-1]:
        M *= s
    if D >= 2048:
        tg = 512
    elif D >= 512:
        tg = 256
    elif D >= 128:
        tg = 128
    else:
        tg = 32
    eps_arr = mx.array([eps], dtype=mx.float32)
    outs = kernel(
        inputs=[x, residual, weight, eps_arr],
        template=[("T", x.dtype)],
        grid=(M * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[shape, shape],
        output_dtypes=[x.dtype, x.dtype],
    )
    return (outs[0], outs[1])
