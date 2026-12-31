import mlx.core as mx


def build_kernel():
    source = r"""
    const uint D = uint(x_shape[x_ndim - 1]);
    const uint S = uint(x_shape[x_ndim - 2]);
    const uint half_d = D / 2u;
    uint total = 1u;
    for (int d = 0; d < x_ndim; ++d) { total *= uint(x_shape[d]); }
    const uint npairs = total / 2u;
    const uint base_pair = thread_position_in_grid.x * 4u;
    if (base_pair >= npairs) return;

    const uint r = base_pair / half_d;
    const uint i0 = base_pair - r * half_d;
    const uint s = r % S;
    const uint xb = r * D + i0;
    const uint cb = s * half_d + i0;

    if (i0 + 3u < half_d && base_pair + 3u < npairs) {
        float c0 = static_cast<float>(cos_t[cb]);
        float c1 = static_cast<float>(cos_t[cb + 1u]);
        float c2 = static_cast<float>(cos_t[cb + 2u]);
        float c3 = static_cast<float>(cos_t[cb + 3u]);
        float s0 = static_cast<float>(sin_t[cb]);
        float s1 = static_cast<float>(sin_t[cb + 1u]);
        float s2 = static_cast<float>(sin_t[cb + 2u]);
        float s3 = static_cast<float>(sin_t[cb + 3u]);
        float a0 = static_cast<float>(x[xb]);
        float a1 = static_cast<float>(x[xb + 1u]);
        float a2 = static_cast<float>(x[xb + 2u]);
        float a3 = static_cast<float>(x[xb + 3u]);
        float b0 = static_cast<float>(x[xb + half_d]);
        float b1 = static_cast<float>(x[xb + half_d + 1u]);
        float b2 = static_cast<float>(x[xb + half_d + 2u]);
        float b3 = static_cast<float>(x[xb + half_d + 3u]);
        out[xb]                = static_cast<T>(a0 * c0 - b0 * s0);
        out[xb + 1u]           = static_cast<T>(a1 * c1 - b1 * s1);
        out[xb + 2u]           = static_cast<T>(a2 * c2 - b2 * s2);
        out[xb + 3u]           = static_cast<T>(a3 * c3 - b3 * s3);
        out[xb + half_d]       = static_cast<T>(b0 * c0 + a0 * s0);
        out[xb + half_d + 1u]  = static_cast<T>(b1 * c1 + a1 * s1);
        out[xb + half_d + 2u]  = static_cast<T>(b2 * c2 + a2 * s2);
        out[xb + half_d + 3u]  = static_cast<T>(b3 * c3 + a3 * s3);
    } else {
        for (uint u = 0u; u < 4u; ++u) {
            uint p = base_pair + u;
            if (p >= npairs) break;
            uint rr = p / half_d;
            uint i = p - rr * half_d;
            uint ss = rr % S;
            float c  = static_cast<float>(cos_t[ss * half_d + i]);
            float sn = static_cast<float>(sin_t[ss * half_d + i]);
            uint bb = rr * D + i;
            float x1 = static_cast<float>(x[bb]);
            float x2 = static_cast<float>(x[bb + half_d]);
            out[bb]          = static_cast<T>(x1 * c - x2 * sn);
            out[bb + half_d] = static_cast<T>(x2 * c + x1 * sn);
        }
    }
    """
    return mx.fast.metal_kernel(
        name="rope_neox_k",
        input_names=["x", "cos_t", "sin_t"],
        output_names=["out"],
        source=source,
        header="",
        ensure_row_contiguous=True,
    )


def run_kernel(kernel, x, cos, sin, offset=0, **scalars):
    npairs = x.size // 2
    nthreads = (npairs + 3) // 4
    tg = 256
    grid_x = ((nthreads + tg - 1) // tg) * tg
    cos = cos.astype(x.dtype) if cos.dtype != x.dtype else cos
    sin = sin.astype(x.dtype) if sin.dtype != x.dtype else sin
    outs = kernel(
        inputs=[x, cos, sin],
        template=[("T", x.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return outs[0]
