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

    // Single pass: add (rounded to T like the unfused reference), store residual,
    // keep values in registers, accumulate sum of squares in fp32.
    float vals[16];
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        uint c = tid + i * tpg;
        float v = 0.0f;
        if (c < D) {
            T r = static_cast<T>(static_cast<float>(x[base + c]) + static_cast<float>(residual[base + c]));
            updated_residual[base + c] = r;
            v = static_cast<float>(r);
        }
        vals[i] = v;
        acc += v * v;
    }
    // Fallback for very wide rows (D > 16 * tpg): second-chunk accumulate via memory.
    for (uint c = tid + 16u * tpg; c < D; c += tpg) {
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

    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        uint c = tid + i * tpg;
        if (c < D) {
            out_normed[base + c] = static_cast<T>(vals[i] * inv * static_cast<float>(weight[c]));
        }
    }
    for (uint c = tid + 16u * tpg; c < D; c += tpg) {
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
    tg = ((D + 15) // 16 + 31) // 32 * 32
    tg = max(32, min(1024, tg))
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
