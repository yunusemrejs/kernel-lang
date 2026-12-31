import mlx.core as mx


def build_kernel():
    source = r"""
    const uint total = uint(gate_shape[0]) * (gate_ndim > 1 ? uint(gate_shape[1]) : 1u);
    const uint base = thread_position_in_grid.x * 4u;
    if (base + 3u < total) {
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            float g = static_cast<float>(gate[base + u]);
            float v = static_cast<float>(up[base + u]);
            float s = g / (1.0f + metal::exp(-g));
            out[base + u] = static_cast<T>(s * v);
        }
    } else {
        for (uint u = 0u; u < 4u; ++u) {
            if (base + u < total) {
                float g = static_cast<float>(gate[base + u]);
                float v = static_cast<float>(up[base + u]);
                float s = g / (1.0f + metal::exp(-g));
                out[base + u] = static_cast<T>(s * v);
            }
        }
    }
    """
    return mx.fast.metal_kernel(
        name="fused_silu_mul",
        input_names=["gate", "up"],
        output_names=["out"],
        source=source,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, gate, up, **scalars):
    total = 1
    for s in gate.shape:
        total *= int(s)
    threads_needed = (total + 3) // 4
    tg = 256
    grid_x = ((threads_needed + tg - 1) // tg) * tg
    if grid_x < tg:
        grid_x = tg
    outs = kernel(
        inputs=[gate, up],
        template=[("T", gate.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[gate.shape],
        output_dtypes=[gate.dtype],
    )
    return outs[0]
