import mlx.core as mx

_SOURCE = r"""
const uint N = uint(x_shape[0]) ;
"""

def build_kernel():
    source = r"""
    const uint base = thread_position_in_grid.x * 4u;
    const uint N = uint(total[0]);
    const float k0 = 0.7978845608028654f;
    const float k1 = 0.044715f;
    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        uint i = base + u;
        if (i < N) {
            float v = static_cast<float>(x[i]);
            float inner = k0 * (v + k1 * v * v * v);
            // tanh via exp, clamped for numerical safety
            float t = metal::clamp(inner, -15.0f, 15.0f);
            float e = metal::exp(2.0f * t);
            float th = (e - 1.0f) / (e + 1.0f);
            float r = 0.5f * v * (1.0f + th);
            out[i] = static_cast<T>(r);
        }
    }
    """
    return mx.fast.metal_kernel(
        name="gelu_tanh_approx",
        input_names=["x", "total"],
        output_names=["out"],
        source=source,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, x, **scalars):
    n = 1
    for s in x.shape:
        n *= int(s)
    total = mx.array([n], dtype=mx.uint32)
    tg = 256
    threads = (n + 3) // 4
    grid_x = ((threads + tg - 1) // tg) * tg
    if grid_x == 0:
        grid_x = tg
    outs = kernel(
        inputs=[x, total],
        template=[("T", x.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return outs[0]
