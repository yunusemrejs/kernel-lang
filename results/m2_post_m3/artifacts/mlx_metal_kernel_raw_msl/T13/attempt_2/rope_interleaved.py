import mlx.core as mx


def build_kernel():
    # Each thread handles 4 pairs (8 contiguous elements). With half: 16 B loads/stores.
    # half_d is even in all shapes (D=32/64/128 -> half_d >= 16), but guard generally.
    source = r"""
    const uint D = uint(x_shape[x_ndim - 1]);
    const uint S = uint(x_shape[x_ndim - 2]);
    const uint half_d = D >> 1;
    uint total = 1u;
    for (int d = 0; d < x_ndim; ++d) { total *= uint(x_shape[d]); }
    const uint npairs = total >> 1;
    const uint p0 = thread_position_in_grid.x * 4u;
    if (p0 >= npairs) return;

    if ((half_d & 3u) == 0u && p0 + 3u < npairs) {
        // 4 pairs share the same row/s since half_d % 4 == 0
        const uint k = p0 % half_d;
        const uint s = (p0 / half_d) % S;
        const uint cidx = s * half_d + k;
        const uint xb = 2u * p0;
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            const float c  = static_cast<float>(cos_t[cidx + u]);
            const float sn = static_cast<float>(sin_t[cidx + u]);
            const float x0 = static_cast<float>(x[xb + 2u * u]);
            const float x1 = static_cast<float>(x[xb + 2u * u + 1u]);
            out[xb + 2u * u]      = static_cast<T>(x0 * c - x1 * sn);
            out[xb + 2u * u + 1u] = static_cast<T>(x1 * c + x0 * sn);
        }
    } else {
        for (uint u = 0u; u < 4u; ++u) {
            const uint p = p0 + u;
            if (p >= npairs) break;
            const uint k = p % half_d;
            const uint s = (p / half_d) % S;
            const uint cidx = s * half_d + k;
            const float c  = static_cast<float>(cos_t[cidx]);
            const float sn = static_cast<float>(sin_t[cidx]);
            const float x0 = static_cast<float>(x[2u * p]);
            const float x1 = static_cast<float>(x[2u * p + 1u]);
            out[2u * p]      = static_cast<T>(x0 * c - x1 * sn);
            out[2u * p + 1u] = static_cast<T>(x1 * c + x0 * sn);
        }
    }
    """
    return mx.fast.metal_kernel(
        name="rope_interleaved",
        input_names=["x", "cos_t", "sin_t"],
        output_names=["out"],
        source=source,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, x, cos, sin, offset=0, **kwargs):
    total = 1
    for d in x.shape:
        total *= d
    npairs = total // 2
    nthreads = (npairs + 3) // 4
    tg = 256
    grid_x = ((nthreads + tg - 1) // tg) * tg
    outs = kernel(
        inputs=[x, cos, sin],
        template=[("T", x.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return outs[0]
