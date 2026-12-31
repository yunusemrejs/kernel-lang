import mlx.core as mx

_SOURCE = r"""
uint total = 1u;
for (int d = 0; d < x_ndim; ++d) { total *= uint(x_shape[d]); }
const uint base = thread_position_in_grid.x * 4u;
if (base + 3u < total) {
    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        float v = static_cast<float>(x[base + u]);
        float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
        float y = 0.5f * v * (1.0f + metal::tanh(inner));
        out[base + u] = static_cast<T>(y);
    }
} else {
    for (uint u = 0u; u < 4u; ++u) {
        uint idx = base + u;
        if (idx < total) {
            float v = static_cast<float>(x[idx]);
            float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
            float y = 0.5f * v * (1.0f + metal::tanh(inner));
            out[idx] = static_cast<T>(y);
        }
    }
}
"""


def build_kernel():
    return mx.fast.metal_kernel(
        name="gelu_tanh_approx_kernel",
        input_names=["x"],
        output_names=["out"],
        source=_SOURCE,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, *inputs, **scalars):
    x = inputs[0]
    total = 1
    for s in x.shape:
        total *= int(s)
    if total == 0:
        return mx.zeros(x.shape, dtype=x.dtype)
    n_threads = (total + 3) // 4
    tg = 256 if n_threads >= 256 else 32
    grid_x = ((n_threads + tg - 1) // tg) * tg
    outs = kernel(
        inputs=[x],
        template=[("T", x.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return outs[0]
