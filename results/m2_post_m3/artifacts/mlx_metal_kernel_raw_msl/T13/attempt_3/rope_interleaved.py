import mlx.core as mx


def build_kernel():
    # 2D launch: x = pair-quads inside a row, y = flattened (B*H*S) row.
    # Removes the per-thread 64-bit-ish div/mod chain; only one `% S` per thread.
    source = r"""
    const uint D = uint(x_shape[x_ndim - 1]);
    const uint S = uint(x_shape[x_ndim - 2]);
    const uint half_d = D >> 1;
    const uint row = thread_position_in_grid.y;
    const uint k0 = thread_position_in_grid.x * 4u;
    if (k0 >= half_d) return;
    const uint s = row % S;
    const uint cb = s * half_d + k0;
    const uint xb = row * D + 2u * k0;

    if (k0 + 3u < half_d) {
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            const float c  = static_cast<float>(cos_t[cb + u]);
            const float sn = static_cast<float>(sin_t[cb + u]);
            const float x0 = static_cast<float>(x[xb + 2u * u]);
            const float x1 = static_cast<float>(x[xb + 2u * u + 1u]);
            out[xb + 2u * u]      = static_cast<T>(x0 * c - x1 * sn);
            out[xb + 2u * u + 1u] = static_cast<T>(x1 * c + x0 * sn);
        }
    } else {
        for (uint u = 0u; u < 4u; ++u) {
            if (k0 + u >= half_d) break;
            const float c  = static_cast<float>(cos_t[cb + u]);
            const float sn = static_cast<float>(sin_t[cb + u]);
            const float x0 = static_cast<float>(x[xb + 2u * u]);
            const float x1 = static_cast<float>(x[xb + 2u * u + 1u]);
            out[xb + 2u * u]      = static_cast<T>(x0 * c - x1 * sn);
            out[xb + 2u * u + 1u] = static_cast<T>(x1 * c + x0 * sn);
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
    D = x.shape[-1]
    half_d = D // 2
    rows = 1
    for d in x.shape[:-1]:
        rows *= d
    gx = (half_d + 3) // 4
    tgx = min(gx, 256)
    tgy = max(1, min(rows, 256 // tgx))
    outs = kernel(
        inputs=[x, cos, sin],
        template=[("T", x.dtype)],
        grid=(gx, rows, 1),
        threadgroup=(tgx, tgy, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return outs[0]
