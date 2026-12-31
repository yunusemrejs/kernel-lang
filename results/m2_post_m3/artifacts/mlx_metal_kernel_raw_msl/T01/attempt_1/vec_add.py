import mlx.core as mx

_SRC = r"""
    const uint total = uint(a_shape[0]);
    for (int d = 1; d < a_ndim; ++d) { total_dummy: ; }
"""

_BODY = r"""
    uint total = 1u;
    for (int d = 0; d < a_ndim; ++d) { total *= uint(a_shape[d]); }
    const uint base = thread_position_in_grid.x * 4u;
    if (base + 3u < total) {
        float r0 = static_cast<float>(a[base])      + static_cast<float>(b[base]);
        float r1 = static_cast<float>(a[base + 1u]) + static_cast<float>(b[base + 1u]);
        float r2 = static_cast<float>(a[base + 2u]) + static_cast<float>(b[base + 2u]);
        float r3 = static_cast<float>(a[base + 3u]) + static_cast<float>(b[base + 3u]);
        out[base]      = static_cast<T>(r0);
        out[base + 1u] = static_cast<T>(r1);
        out[base + 2u] = static_cast<T>(r2);
        out[base + 3u] = static_cast<T>(r3);
    } else {
        for (uint u = 0u; u < 4u; ++u) {
            uint idx = base + u;
            if (idx < total) {
                out[idx] = static_cast<T>(static_cast<float>(a[idx]) + static_cast<float>(b[idx]));
            }
        }
    }
"""


def build_kernel():
    return mx.fast.metal_kernel(
        name="vec_add_raw",
        input_names=["a", "b"],
        output_names=["out"],
        source=_BODY,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, *inputs, **scalars):
    a, b = inputs[0], inputs[1]
    total = 1
    for s in a.shape:
        total *= s
    threads_needed = (total + 3) // 4
    tg = 256
    grid_x = ((threads_needed + tg - 1) // tg) * tg
    if grid_x < tg:
        grid_x = tg
    outs = kernel(
        inputs=[a, b],
        template=[("T", a.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[a.shape],
        output_dtypes=[a.dtype],
    )
    return outs[0]
