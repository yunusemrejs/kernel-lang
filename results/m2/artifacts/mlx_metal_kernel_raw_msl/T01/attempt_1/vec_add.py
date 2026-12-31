import mlx.core as mx


def build_kernel():
    source = r"""
    const uint N = uint(a_shape[0]);
    const uint base = thread_position_in_grid.x * 4u;
    if (base + 3u < N) {
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            out[base + u] = a[base + u] + b[base + u];
        }
    } else {
        for (uint u = 0u; u < 4u; ++u) {
            if (base + u < N) {
                out[base + u] = a[base + u] + b[base + u];
            }
        }
    }
    """
    return mx.fast.metal_kernel(
        name="vec_add",
        input_names=["a", "b"],
        output_names=["out"],
        source=source,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, *inputs, **scalars):
    a, b = inputs[0], inputs[1]
    n = int(a.size)
    threads_needed = (n + 3) // 4
    tg = 256
    if threads_needed < tg:
        tg = max(32, ((threads_needed + 31) // 32) * 32)
    grid_x = ((threads_needed + tg - 1) // tg) * tg
    outputs = kernel(
        inputs=[a, b],
        template=[("T", a.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[a.shape],
        output_dtypes=[a.dtype],
    )
    return outputs[0]
